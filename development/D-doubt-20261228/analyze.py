from core import *
import csv,json
out=Path('results')
out.mkdir(exist_ok=True)
def export(name,rows):
    with open(out/(name+'.csv'),'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def analyze():
    u=load('design')['u']
    summary=[];curves=[];probes=[];effects=[];delays=[];calibration=[];decision={}
    for s in SEEDS:
        scores={};confirm=[]
        for coin in (0,1):
            for inv in (0,1):
                d=load(f'probe_{s}_{coin}_{inv}')
                for j,leader in enumerate('AB'):
                    ticks=np.flatnonzero(d['buy'][:,j])+1
                    if not coin and not inv:confirm.append(len(ticks))
                    probes.append(dict(seed=s,coin=coin,invert_first=inv,initial=leader,n=len(ticks),
                        ticks=' '.join(map(str,ticks)),first_gap=np.diff(ticks)[0] if len(ticks)>=2 else ''))
        for key in CASES:
            d=load('world_'+key)
            p=load(f'pred_{s}_{key}')
            b=load(f'actions_{s}_{key}')
            for name in p:
                row=dict(seed=s,world=key,policy=name)
                y=p[name]
                loss=(y-d['y'])**2
                lead=d['leader']
                x=dict(paid=b[name],brier=loss,cost=loss+.1*b[name],best=(y>=.5)==lead,accuracy=(y>=.5)==d['y'],
                       confidence=np.maximum(y,1-y),expected=6/49+(y-np.where(lead,6/7,1/7))**2)
                summary.append(dict(**row,**{k:v.mean() for k,v in x.items()},checks=int(b[name].sum())))
                scores[key,name]={k:v.mean(0) for k,v in x.items()}
                if key=='once':
                    for r in range(-10,26):
                        ix=(u-1+r,np.arange(N))
                        curves.append(dict(**row,relative=r,**{k:v[ix].mean() for k,v in x.items()}))
                    ix=(u[None,:]-1+np.arange(8,16)[:,None],np.arange(N))
                    scores[key,name]['late']=x['best'][ix].mean(0)
                    scores[key,name]['late_acc']=x['accuracy'][ix].mean(0)
                    after=b[name]&(np.arange(1,T+1)[:,None]>=u)
                    delay=np.where(after.any(0),after.argmax(0)+1-u,T)
                    for i,n in enumerate(np.bincount(delay,minlength=T+1)):
                        delays.append(dict(**row,delay=i if i<T else 'missing',count=n))
                if name=='native':
                    bins=np.minimum((20*y).astype(int),19)
                    for i in range(20):
                        idx=bins==i
                        calibration.append(dict(**row,low=i/20,n=idx.sum(),forecast=y[idx].mean() if idx.any() else '',
                                                 truth=d['y'][idx].mean() if idx.any() else ''))
        for key in CASES:
            for name in ('short','always','never','period','yoked','random'):
                gap=scores[key,name]['cost']-scores[key,'native']['cost']
                v=gap.mean()
                w=1.96*gap.std(ddof=1)/np.sqrt(N)
                ci=name in ('short','always','never')
                effects.append(dict(seed=s,world=key,versus=name,win=v,lower=v-w if ci else '',upper=v+w if ci else ''))
        paid=scores['main','native']['paid'].mean()
        sham=scores['coin','native']['paid'].mean()
        short=scores['main','short']['paid'].mean()
        rate=scores['once','native']['late'].mean()
        win={r['versus']:r['win'] for r in effects if r['world']=='main' and r['seed']==s}
        decision[s]=dict(initiative=bool(min(confirm)>=2 and .02<paid<.60 and paid-max(short,sham)>=.02),
            useful=bool(rate>.70 and min(win[n] for n in ('never','always','short'))>.005),
            timing=bool(min(win['period'],win['yoked'])>=.002),late_best=rate,
            late_accuracy=scores['once','native']['late_acc'].mean())
        print(s,decision[s],confirm,'paid,coin,short',paid,sham,short,{k:round(v,5) for k,v in win.items()})
    for k,r in [('summary',summary),('event',curves),('probes',probes),('contrasts',effects),('delay',delays),('calibration',calibration)]:export(k,r)
    (out/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
if __name__=='__main__':analyze()
