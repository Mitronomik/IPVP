"""Read-only scoring. Walsh basis and ground truth are confined to evaluation."""
import sys,csv,math
from pathlib import Path
import numpy as np
from scipy.stats import t
from run35 import ROOT,COHORT,MODES,ROUTES,CUBE,world,read,execute

out=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
out.mkdir(parents=True,exist_ok=True)
def write(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(float(v),10) if isinstance(v,(float,np.floating)) else v
                             for k,v in row.items()})

def program(code):
    n=code[0]
    parts=[str(code[1]+1)]
    for bit,gate in zip(code[2:n+1],code[7:].reshape(5,4)):
        parts.append(''.join('+' if v>0 else '-' for v in gate)+'('+str(bit+1)+')')
    return ' '.join(parts)

def system(rows):
    def total(mode,stat,route='learned'):
        return sum(r[stat] for r in rows if r['mode'] in mode and r['route']==route)
    stats={m+'_start':total(m,'start') for m in MODES}
    stats.update({m+'_hit':total(m,'hit') for m in 'TF'})
    stats.update({m+'_useful':total(m,'useful') for m in 'LP'})
    stats['X_adopt']=total('X','adopt')
    for route in ROUTES:
        stats[route]=total('TF','hit',route)
    req=[min(stats[m+'_start'] for m in 'TF')>=5,
         min(stats[m+'_hit'] for m in 'TF')>=4,
         max(stats[m+'_start'] for m in 'LPX')<=2,
         min(stats[m+'_useful'] for m in 'LP')>=6,stats['X_adopt']<=1,
         stats['learned']-max(stats['initial'],stats['shuffled'])>=3]
    stats['failed']=' '.join(k for k,v in zip(['trigger','transfer','specificity','retain','noise','gain'],req) if not v)
    stats['passed']=int(all(req))
    return stats

def interval(a):
    mean=np.mean(a)
    err=t.ppf(.975,len(a)-1)*np.std(a,ddof=1)/math.sqrt(len(a))
    return mean,mean-err,mean+err

def wilson(k,n):
    z=1.959963984540054
    center=(k+z*z/2)/(n+z*z)
    delta=z*math.sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
    return max(0.,center-delta),min(1.,center+delta)

def score():
    high=np.array([CUBE[:,mask].prod(1) for mask in CUBE>0 if mask.sum()>2])
    systems,rows,schemes=[],[],[]
    for row in COHORT:
        seed=int(row['seed'])
        group='pilot' if row['group']=='pilot' else row['origin']
        meta,a=read(ROOT/f'artifacts/circuit_{seed}.zip')
        assert meta['row']==row and meta['modes']==MODES and meta['routes']==ROUTES
        first=len(rows)
        for i in range(48):
            rep,m=divmod(i,6)
            order,axes,w,rules=world(seed,rep)
            key=dict(group=group,seed=seed,rep=rep+1,mode=MODES[m])
            signs=execute(CUBE,a['code'][i])
            energy=((signs@high.T/64)**2).sum(1)
            exact=np.abs(signs[:,order]@rules[m])==64
            probs=a['probabilities'][i].mean(1)
            actual=a['exam'][i].sum(1)
            miss=probs[5:].max()<=.52
            for j in range(4):
                schemes.append(dict(**key,method=ROUTES[j],chain=program(a['code'][i,j]),
                    high=energy[j],exact=int(exact[j]),expected=probs[j+1],
                    linear=probs[5],quadratic=probs[6],check=a['checks'][i,j,1]))
            for k,route in enumerate(ROUTES):
                j=k if k<4 else 0
                on=int(a['search'][i,k])
                choice=a['choice'][i,k]
                sel=[0,j+1,5,6][choice]
                new=choice==1
                good=probs[sel]>.52
                assert not new or on
                hit=new and good and miss and energy[j]>.01
                rows.append(dict(**key,route=route,start=on,choice=choice,adopt=int(choice!=0),
                    new=int(new),old_miss=int(miss),available=int(probs[j+1]>.52),
                    start_good=int(on and probs[j+1]>.52),useful=int(good),hit=int(hit),
                    exact_hit=int(hit and exact[j]),expected=probs[sel],successes=actual[sel],
                    net=probs[sel]-.5-.02*(choice!=0)))
        systems.append(dict(group=group,seed=seed,**system(rows[first:])))
    write('systems',systems)
    write('programs',schemes)
    write('episodes',rows)
    summary,tests=[],[]
    for group in ('16','16F','pilot'):
        lines=[s for s in systems if s['group']==group]
        n=len(lines)
        passed=sum(s['passed'] for s in lines)
        lo,hi=wilson(passed,n)
        tests.append(dict(group=group,measure='pass',n=n,value=passed/n,lower=lo,upper=hi))
        for route in ROUTES:
            diff=[(s['learned']-s[route])/16 for s in lines]
            avg,lo,hi=interval(diff)
            tests.append(dict(group=group,measure='minus_'+route,n=n,value=avg,lower=lo,upper=hi))
            for modes in [*MODES,'TF']:
                sub=[r for r in rows if r['group']==group and r['route']==route and r['mode'] in modes]
                assert len(sub)==n*8*len(modes)
                counts={k:sum(r[k] for r in sub) for k in ('start','old_miss','available','start_good','adopt','new','useful','hit','exact_hit')}
                mean,lo,hi=interval([sum(r['hit'] for r in sub if r['seed']==s['seed'])/(8*len(modes)) for s in lines])
                summary.append(dict(group=group,route=route,mode=modes,n=len(sub),**counts,
                    expected=np.mean([r['expected'] for r in sub]),observed=np.mean([r['successes'] for r in sub])/1024,
                    net=np.mean([r['net'] for r in sub]),fraction=mean,lower=lo,upper=hi))
    write('summary',summary)
    write('intervals',tests)

if __name__=='__main__':
    score()
