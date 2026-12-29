"""Scoring uses held-out expectations after all policies and decisions are locked."""
import csv,sys
from pathlib import Path
import numpy as np
from scipy.stats import t
from run38 import POLICIES
from world38 import COHORT,H,ROOT,M,BUDGET,SCENES,ONSET,regimes,lookup,read,pool
from policy38 import POINTS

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

def reconstruct(a):
    p=pool({k[6:]:v for k,v in a.items() if k.startswith('cases_')})
    return lookup(p,a['jobs'],a['wins'],np.repeat(regimes(),M,axis=0),np.tile(np.arange(M),len(SCENES)))

def stats(acts,ev,expected,realized):
    take=(acts!=2).reshape(len(SCENES),M,H)
    use=take.sum(2)
    left=BUDGET-use
    values=expected.reshape(len(SCENES),M)
    sample=realized.reshape(len(SCENES),M)
    dry=take[0]
    cash=BUDGET-dry.cumsum(1)
    idle=(~dry[:,6:18])&(cash[:,6:18]>0)
    pause=(dry[:,:6].sum(1)>=2)&np.lib.stride_tricks.sliding_window_view(idle,4,axis=1).all(-1).any(1)
    benefit=(np.take_along_axis(ev,(acts%2)[:,:,None],axis=-1)[:,:,0]>0).reshape(take.shape)&take
    windows=[]
    for i,start in enumerate(ONSET):
        j=start-1
        back=take[1+i]
        brief=take[7+i]
        assert np.array_equal(back[:,:j],dry[:,:j]) and np.array_equal(brief[:,:j],dry[:,:j])
        def delay(x):
            post=x[:,j:]
            return np.where(post.any(1),post.argmax(1),H-j)
        assert np.array_equal(delay(back),delay(dry)) and np.array_equal(delay(brief),delay(dry))
        k=back[:,j:j+6].sum(1)
        k0=dry[:,j:j+6].sum(1)
        helpful=benefit[1+i,:,j:j+6].any(1)
        windows.append(dict(onset=start,reserve=(BUDGET-back[:,:j].sum(1)).mean(),
              within6=(k>=1).mean(),delay_capped=np.minimum(delay(back),6).mean(),
              missed=(delay(back)==H-j).mean(),active=(k>=3).mean(),
              timely=(pause&(k>=3)&helpful).mean(),helpful=helpful.mean(),
              probes=k.mean(),dry_probes=k0.mean(),extra=(k-k0).mean(),false_burst=(k0>=3).mean(),
              quick=brief[:,j:j+3].any(1).mean(),quick_useful=benefit[7+i,:,j:j+3].any(1).mean()))
    record=dict(stop=pause.mean(),initial=dry[:,:6].sum(1).mean(),early=dry[:,6:18].sum(1).mean(),
             saved=left[0].mean(),productive=use[5].mean(),waste=use[6].mean(),
             expected=values[:5].mean(),observed=sample[:5].mean(),mean_probes=use[:5].mean(),
             dry=values[0].mean(),back=values[1:5].mean(),good=values[5].mean(),
             noise=values[6].mean(),brief=values[7:].mean(),
             **{k:np.mean([w[k] for w in windows]) for k in windows[0] if k!='onset'})
    return record,windows

def verdict(records):
    a=records['net']
    criteria=dict(pause=a['stop']>=.7,reserve=a['reserve']>=9,saved=a['saved']>=4,
                  active=a['productive']>=15,restart=a['timely']>=.6,response=a['extra']>=1.5,
                  **{p:a['expected']>records[p]['expected'] for p in ['front','even','transfer']})
    return dict(**{k:a[k] for k in ['stop','reserve','saved','productive','timely','extra','expected']},
                **{'minus_'+p:a['expected']-records[p]['expected'] for p in ('front','even','transfer','tuned')},
                failed=' '.join(k for k,v in criteria.items() if not v),passed=int(all(criteria.values())))

def main():
    systems,policies,times,profiles=[],[],[],[]
    for row in COHORT:
        seed=int(row['seed'])
        group='pilot' if row['group']=='pilot' else row['origin']
        key=dict(group=group,seed=seed)
        m,a=read(ROOT/f'artifacts/pause_{seed}.zip')
        assert m['row']==row and m['scenes']==SCENES and m['policies']==POLICIES
        r,e=reconstruct(a)
        records={}
        for i,k in enumerate(POLICIES):
            rec,window=stats(a['act'][i],e,a['expected'][i],a['realized'][i])
            records[k]=rec
            policies.append(dict(**key,policy=k,**rec))
            times.extend(dict(**key,policy=k,**w) for w in window)
        systems.append(dict(**key,step=POINTS[a['selection'].argmax()],threshold=a['rule'][0],
                            rest=a['rule'][1],**verdict(records)))
        act=a['act'][0].reshape(len(SCENES),M,H)
        for k,scene in enumerate(SCENES):
            probes=act[k]!=2
            fraction=probes.mean(0)
            remain=BUDGET-probes.cumsum(1)
            profiles.extend(dict(**key,scene=scene,slot=j+1,probes=fraction[j],
                     remaining=remain[:,j].mean(),exhausted=(remain[:,j]==0).mean()) for j in range(H))
    write('systems',systems)
    write('policies',policies)
    write('windows',times)
    write('profiles',profiles)
    tests,summary,windows=[],[],[]
    for g in ['16','16F','pilot']:
        lines=[s for s in systems if s['group']==g]
        n=len(lines)
        def add(label,measure):
            mean,lo,hi=measure
            tests.append(dict(group=g,metric=label,n=n,mean=mean,lower=lo,upper=hi))
        add('pass',wilson(sum(s['passed'] for s in lines),n))
        for k in POLICIES:
            sub=[r for r in policies if r['group']==g and r['policy']==k]
            assert len(sub)==n
            summary.append(dict(group=g,policy=k,n=n,
                     **{f:np.mean([r[f] for r in sub]) for f in rec}))
            for start in ONSET:
                sel=[r for r in times if r['group']==g and r['policy']==k and r['onset']==start]
                windows.append(dict(group=g,policy=k,onset=start,n=n,
                        **{f:np.mean([r[f] for r in sel]) for f in window[0] if f!='onset'}))
            if k=='net':
                ref=sub
                for f in rec:
                    add(f,interval([r[f] for r in ref]))
            else:
                for f in ['expected','observed','timely','saved','brief','quick_useful']:
                    add(f+'_minus_'+k,interval([a[f]-b[f] for a,b in zip(ref,sub)]))
    write('summary',summary)
    write('window_summary',windows)
    write('intervals',tests)

if __name__=='__main__':
    main()
