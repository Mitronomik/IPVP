"""Metrics after learning with exact terminal expectations from the simulator."""
from simulator import seeds,R,T,N,K
import numpy as np
import csv,json
from pathlib import Path
from adapt import names
def write(name,rows):
    with open('results/'+name+'.csv','x') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def sigmoid(x):return 1/(1+np.exp(-x))
def calculate():
    progress=[];terminal=[];ref=[];snap=[];summary=[];checks={}
    for seed in seeds:
        env=np.load(f'raw/env{seed}.npz')
        test=env['test'];train=env['train'];base=env['base'];y=env['y']
        for w,r in enumerate(R):
            A,B=(env['law'][w]*np.arange(9)).sum(axis=(1,2,3))
            gap=A-B
            frozen=sigmoid(y)
            initial_loss=(A+frozen*(test-gap)).mean()
            initial_area=np.trapezoid(frozen,test)
            best=A+np.minimum(test-gap,0.)
            ref.append(dict(seed=seed,world=w,r=r,A=A,B=B,gap=gap,area=initial_area,
                init_loss=initial_loss,best_loss=best.mean(),init_regret=initial_loss-best.mean(),
                init_area_error=abs(initial_area-np.clip(gap,0,.08)),p020=frozen[10],p048=frozen[24],p070=frozen[35]))
            tr=np.load(f'raw/trace{seed}_{w}.npz')
            z=tr['z'];mem=tr['memory'];counts=tr['counts']
            p=sigmoid(z[:,:,None]+y)
            prices=A+p*(test-gap)
            pt=sigmoid(z[:,:,None]+base)
            excess=((pt[:,:-1]-pt[:,0:1])*(train-gap)).mean(axis=2)*N*K
            realized=(counts*np.arange(9)).sum(axis=(2,3,4,5,6))+(counts[:,:,:,1].sum(axis=(3,4,5))*train).sum(2)
            observed=np.full_like(z,np.nan)
            ok=(mem[:,:,:,0]>0).all(axis=2)
            observed[ok]=mem[:,:,0,1][ok]/mem[:,:,0,0][ok]-mem[:,:,1,1][ok]/mem[:,:,1,0][ok]
            with open(f'raw/profiles{seed}_{w}.npz','xb') as f:
                np.savez_compressed(f,fee=test,p=p,expected_cost=prices,excess_cost=prices-best,
                     p_train=pt,learning_excess=excess,realized_total=realized,ideal_first_B=(gap>test))
            for i in range(len(z)):
                method=names[i//5]
                for k in range(T+1):
                    prob=p[i,k]
                    area=np.trapezoid(prob,test)
                    row=dict(seed=seed,world=w,method=method,rep=i%5,k=k,episodes=k*N*K,z=z[i,k],
                       countA=int(mem[i,k,0,0]),countB=int(mem[i,k,1,0]),
                       estimate=observed[i,k] if method!='direct' and ok[i,k] else '',
                       p020=prob[10],p048=prob[24],p070=prob[35],area=area,
                       area_error=abs(area-np.clip(gap,0,.08)),cost=prices[i,k].mean(),
                       regret=prices[i,k].mean()-best.mean(),saved=initial_loss-prices[i,k].mean(),
                       learning_excess=excess[i,:k].sum(),realized_total=realized[i,:k].sum())
                    progress.append(row)
                    if k==T:
                        terminal.append(row)
                        for d,u,l,o in zip(test,prob,prices[i,k],best):
                            snap.append(dict(seed=seed,world=w,method=method,rep=i%5,fee=d,probability=u,cost=l,best=o))
            for m in names[:len(z)//5]:
                rows=terminal[-len(z):]
                runs=[a for a in rows if a['method']==m]
                assert len(runs)==5
                d=dict(seed=seed,world=w,method=m)
                for key in ['estimate','p020','p048','p070','area','area_error','cost','regret','saved','learning_excess']:
                    d[key]=np.median([a[key] for a in runs]) if runs[0][key]!='' else ''
                d['improved']=sum(a['saved']>0 for a in runs)
                summary.append(d)
    for m in ('direct','critic'):
        checks[m]={}
        for seed in seeds:
            current=lambda k,v:next(a for a in summary if a['seed']==seed and a['world']==k and a['method']==v)
            old=next(a for a in ref if a['seed']==seed and a['world']==0)
            a,b,c=[current(w,m) for w in range(3)]
            criteria=dict(original_loss=a['saved']>0,area=a['area_error']<old['init_area_error'],
                less_overpay=a['p048']<.5,retain=a['p020']>.8,
                weak_p=b['p020']<.2,weak_loss=b['saved']>0,strong_p=c['p070']>.8,strong_loss=c['saved']>0,
                beats_early=a['regret']<current(0,'early')['regret'],beats_shuffled=a['regret']<current(0,'shuffled')['regret'])
            if m=='critic':criteria['correct_price_interval']=.020<a['estimate']<.048
            checks[m][seed]={k:bool(v) for k,v in criteria.items()}|{'all':all(criteria.values())}
        checks[m]['all']=all(d['all'] for d in checks[m].values())
    for name,rows in zip(('frozen','progress','terminal','prices','medians'),(ref,progress,terminal,snap,summary)):write(name,rows)
    with open('results/decision.json','x') as f:json.dump(checks,f,indent=2)
    print(len(progress),len(terminal),len(snap),len(summary))
    print({k:v['all'] for k,v in checks.items()})
if __name__=='__main__':calculate()
