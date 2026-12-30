"""Saved evidence only. Resample paired streams, never individual time points."""
import numpy as np
import csv,json
from experiment import ROOT,RAW,T,N,WORLDS,rng
OUT=ROOT/'results'
def get(n):
    with np.load(RAW/(n+'.npz'),allow_pickle=False) as z:
        return dict(z)
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        out=csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
def before(arr,anchor):
    return arr[np.arange(N)[:,None],anchor[:,None]+np.arange(-24,0)].mean(1)
def latency(arr,u,v):
    t=np.arange(T)
    return np.where((t>=u[:,None]) & (t<v[:,None]) & (arr==1),t-u[:,None],T).min(1)
def score():
    OUT.mkdir(exist_ok=True)
    data=get('worlds')
    u,v=data['u'],data['v']
    j=np.arange(N)
    res=rng(91001).integers(0,N//2,size=(5000,N//2))
    def ci(a):
        means=a.reshape(N//2,2).mean(1)[res].mean(1)
        return dict(mean=float(a.mean()),lower95=float(np.quantile(means,.05)),upper95=float(np.quantile(means,.95)))
    panels,profiles,effects,delays=[],[],[],[]
    results={}
    for rep in [1,2,3]:
        main={}
        seen={}
        for world in WORLDS:
            x=data[world][:,16:]
            z=get(world+str(rep))
            assert np.array_equal(z['prob'][z['code']].argmax(2),z['net'])
            assert np.array_equal(z['net'][j^1],z['yoked'])
            arms=dict(**get(world),net=z['net'],yoked=z['yoked'])
            perf={}
            y=data['y'][:,16:]
            for name,a in arms.items():
                answer=(x[:,:,0]+np.where(a==0,x[:,:,1]+x[:,:,2],x[:,:,3]+x[:,:,4]))>=2
                right=(answer==y)
                perf[name]=right.mean(1)
                lag=latency(a,u,v)
                seen[world,name]=latency(a,u,np.full(N,T))
                switches=(a!=np.column_stack((np.zeros(N),a[:,:-1])))
                common=dict(rep=rep,world=world,arm=name)
                panels.append(dict(**common,accuracy=float(right.mean()),B=float(a.mean()),changes=float(switches.sum(1).mean()),
                    before_B=float(before(a,u).mean()),late_B=float(before(a,v).mean()),end_A=float(1-a[:,-24:].mean()),
                    no_B_during=int((lag==T).sum()),first_B_median_if_observed=float(np.median(lag[lag<T])) if (lag<T).any() else 'NA'))
                for typ,anchor in [('switch',u),('return',v)]:
                    delay=lag if typ=='switch' else latency(1-a,v,np.full(N,T))
                    for value,count in zip(*np.unique(delay,return_counts=True)):
                        delays.append(dict(**common,event=typ,lag=int(value) if value<T else 'censored',n=int(count)))
                    for off in range(-32,32,8):
                        idx=anchor[:,None]+np.arange(off,off+8)
                        profiles.append(dict(**common,event=typ,start=off,B=a[j[:,None],idx].mean(),
                            accuracy=right[j[:,None],idx].mean(),switch_rate=switches[j[:,None],idx].mean()))
            for ctrl in ['fixed','yoked','calendar','rule','oracle']:
                interval=ci(perf['net']-perf[ctrl])
                effects.append(dict(rep=rep,world=world,control=ctrl,**interval))
                if (world,ctrl) in [('stable','fixed'),('swap','fixed'),('swap','yoked')]:
                    main[world+'_'+ctrl]=interval
            if world=='swap':
                main['B_increase']=ci(before(z['net'],v)-before(z['net'],u))
                main['return_A']=ci(1-z['net'][:,-24:].mean(1))
        assert np.array_equal(seen['stable','net'],seen['silent','net'])
        floors=dict(stable_fixed=-.005,swap_fixed=.01,swap_yoked=0,B_increase=.5,return_A=.8)
        results[rep]=dict(contrasts=main,passed={k:bool(main[k]['lower95']>f) for k,f in floors.items()},
            stable_no_loss=bool(main['stable_fixed']['mean']>=0),silent_exact=True)
    write('panels.csv',panels)
    write('profiles.csv',profiles)
    write('latency.csv',delays)
    write('contrasts.csv',effects)
    (OUT/'decision.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
if __name__=='__main__':
    score()
