"""Prespecified line-level scoring for B37. No policy fitting."""
import sys,csv
from pathlib import Path
import numpy as np
from scipy.stats import t
from market import COHORT,NAMES,ROOT,H,read
from run37 import POLICIES

OUT=Path(sys.argv[1]) if __name__=='__main__' and len(sys.argv)>1 else ROOT/'results'
OUT.mkdir(exist_ok=True,parents=True)

def write(name,rows):
    with (OUT/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(float(v),10) if isinstance(v,(float,np.floating)) else v
                             for k,v in row.items()})

def interval(a):
    mean=np.mean(a)
    err=t.ppf(.975,len(a)-1)*np.std(a,ddof=1)/np.sqrt(len(a))
    return mean,mean-err,mean+err

def wilson(k,n):
    z=1.959963984540054
    c=(k+z*z/2)/(n+z*z)
    d=z*np.sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
    return k/n,max(0.,c-d),min(1.,c+d)

def proportions(actions):
    return {k:(actions==i).mean() for i,k in enumerate('NRA')}

def verdict(a):
    act=a['act'][0]
    scene=a['regime']
    main=scene<4
    shares=proportions(act[main])
    life_shift=((act[main&(a['life']==4)]==2).mean()-(act[main&(a['life']==2)]==2).mean())
    n=(act[scene==0]==0).mean()-(act[scene==1]==0).mean()
    r=(act[scene==1]==1).mean()-(act[scene==0]==1).mean()
    value=a['expected'][:,main].mean(1)/H
    beats={k:value[0]-value[POLICIES.index(k)] for k in ('fixed','transfer','N_only','R_only')}
    checks=dict(mix=min(shares.values())>=.05,life=life_shift>=.05,
                new=n>=.05,review=r>=.05,**{k:v>0 for k,v in beats.items()})
    switches=[]
    for name,i in [('NR',1),('RN',0)]:
        last=act[scene==NAMES.index(name),-6:]
        switches.append((last==i).mean()-(last==1-i).mean())
    return dict(**shares,life_shift=life_shift,new_shift=n,review_shift=r,
                **{'minus_'+k:v for k,v in beats.items()},late_NR=switches[0],late_RN=switches[1],
                both=int(min(switches)>0),failed=' '.join(k for k,v in checks.items() if not v),
                passed=int(all(checks.values())))

def main():
    systems,policy,phases,selected=[],[],[],[]
    for row in COHORT:
        group='pilot' if row['group']=='pilot' else row['origin']
        seed=int(row['seed'])
        key=dict(group=group,seed=seed)
        m,a=read(ROOT/f'artifacts/budget_{seed}.zip')
        assert m['row']==row and m['policies']==POLICIES
        systems.append(dict(**key,**verdict(a)))
        for j,life in enumerate([2,4]):
            selected.append(dict(**key,life=life,**proportions(a['fixed'][j]),
                tune=a['scores'][:,j].max(),schedule=''.join('NRA'[x] for x in a['fixed'][j])))
        scene=a['regime']
        masks=dict(primary=scene<4,stationary=scene<2,switch=(scene>=2)&(scene<4),
                   two=(scene<4)&(a['life']==2),four=(scene<4)&(a['life']==4),
                   **{k:scene==i for i,k in enumerate(NAMES)})
        for k,mask in masks.items():
            for j,p in enumerate(POLICIES):
                policy.append(dict(**key,subset=k,policy=p,episodes=mask.sum(),
                   **proportions(a['act'][j,mask]),expected=a['expected'][j,mask].mean()/H,
                   observed=a['realized'][j,mask].mean()/H))
        for i,k in enumerate(NAMES):
            for start in range(0,H,6):
                phases.append(dict(**key,world=k,first=start+1,last=start+6,
                           **proportions(a['act'][0,scene==i,start:start+6])))
    write('systems',systems)
    write('fixed',selected)
    write('policies',policy)
    write('phases',phases)
    summary,tests,adapt=[],[],[]
    for g in ('16','16F','pilot'):
        lines=[s for s in systems if s['group']==g]
        n=len(lines)
        def add(kind,label,stats):
            mean,lo,hi=stats
            tests.append(dict(group=g,subset=kind,metric=label,n=n,mean=mean,lower=lo,upper=hi))
        for stat in ['passed','both']:
            add('primary',stat,wilson(sum(s[stat] for s in lines),n))
        for stat in ['life_shift','new_shift','review_shift','late_NR','late_RN']:
            add('primary',stat,interval([s[stat] for s in lines]))
        for k in masks:
            sub=[r for r in policy if r['group']==g and r['subset']==k]
            for p in POLICIES:
                sel=[r for r in sub if r['policy']==p]
                assert len(sel)==n
                summary.append(dict(group=g,subset=k,policy=p,n=n,episodes=sum(r['episodes'] for r in sel),
                   **{f:np.mean([r[f] for r in sel]) for f in ('N','R','A','expected','observed')}))
                if p=='network':
                    ref=sel
                else:
                    for metric in ('expected','observed'):
                        add(k,metric+'_minus_'+p,interval([s[metric]-r[metric] for s,r in zip(ref,sel)]))
        for k in NAMES:
            for start in range(1,H,6):
                sel=[r for r in phases if r['group']==g and r['world']==k and r['first']==start]
                adapt.append(dict(group=g,world=k,first=start,last=start+5,
                                 **{f:np.mean([r[f] for r in sel]) for f in 'NRA'}))
    write('summary',summary)
    write('intervals',tests)
    write('allocation',adapt)

if __name__=='__main__':
    main()
