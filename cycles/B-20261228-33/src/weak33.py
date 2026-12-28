"""33A. End-to-end transfer with low contrast even while fitting the candidate."""
import numpy as np
from pathlib import Path
import sys
from family33 import ROOT,ROWS,PREV,path,source,read,save,same,digest,load,gates,summarize,write
from run33 import take
from run32 import world,A,B,C,D,E,N
from method import HABIT,unit,learn,synthesize,classify,calibrate
from learner import assign
from revise import COST

MODES=('X','weakL','weakP','strongL','strongP')

def trial(seed,rep,label,base,gate,judge):
    mode=label[-1]
    strength=.048 if label.startswith('weak') else .4
    x,a,h,w,rot,_,_=world(seed,rep,False,mode,base)
    extra,_,eh,_,erot,_,_=world(seed+50000000,rep,False,mode,base)
    extra=extra[:6144].copy()
    extra[:,-6:]=extra[:,-6:]@erot.T@rot
    rng=np.random.default_rng([seed,rep,333])
    coin=rng.random(N)
    future=rng.random(6144)
    def prob(i,j,v):
        return .5+strength*h[i:j]*(v@w)
    def bit(i,j,v):
        return (coin[i:j]<prob(i,j,v)).astype(np.int8)
    rng=np.random.default_rng([seed,rep,0,321])
    learner_seed,group_seed,first_seed=map(int,rng.integers(1,2**31,size=3))
    scout=unit(rng.normal(size=(B-A,7)))
    rng.normal(size=7)
    start=unit(rng.normal(size=7))
    cal=unit(rng.normal(size=(D-C,7)))
    side=rng.permutation(np.arange(E-D)%2).astype(np.int8)
    y0=bit(0,A,HABIT)
    net,groups=classify(first_seed,x[:A],a[:A],y0,x[C:])
    evidence=np.array([y0.mean(),gates(base[2],net['loss'])])
    request=gates(gate,evidence)
    probe=HABIT
    log=dict(initial=y0,evidence=evidence,request=np.array(request),h=h,w=w,rotation=rot)
    if request>=.5:
        scout_bit=bit(A,B,scout)
        model=learn(learner_seed,x[A:B],scout,scout_bit)
        route=synthesize(model,x[A:B],start)
        probe=route[-1]
        y=bit(B,C,probe)
        net,groups=classify(group_seed,x[B:C],a[B:C],y,x[C:])
        log.update(scout_bit=scout_bit,route=route,probe_bit=y,**{'scout_'+k:v for k,v in model.items()})
    calibration=bit(C,D,cal)
    table=calibrate(groups[:D-C],cal,calibration)
    directions=unit(table[:,1:])
    trial_act=np.where(side[:,None],directions[groups[D-C:E-C]],HABIT)
    first=bit(D,E,trial_act)
    repeats=np.array([rng.permutation(np.arange(3072)%2) for _ in range(2)],dtype=np.int8)
    eg=assign(net,extra)
    actions=np.where(repeats.ravel()[:,None],directions[eg],HABIT)
    more=(future<.5+strength*eh[:6144]*(actions@w)).astype(np.int8).reshape(2,3072)
    obs=np.array([[bits[arms==j].mean() for j in (0,1)] for bits,arms in
                  zip([first,*more],[side,*repeats])])
    old=gates(base[-1],obs[0])
    new=gates(judge,obs.ravel())
    cmd=directions[groups[E-C:]]
    expected=prob(E,N,cmd).mean()
    log.update(**{'group_'+k:v for k,v in net.items()},groups=groups,extra_groups=eg,extra_h=eh[:6144],
               probe=probe,calibration=calibration,table=table,side=side,first=first,repeats=repeats,more=more,
               observations=obs,old=np.array(old),new=np.array(new),forced=np.array(expected),
               old_bit=bit(E,N,cmd if old>=.5 else HABIT),new_bit=bit(E,N,cmd if new>=.5 else HABIT))
    return log

def run(i):
    row=ROWS[i]
    p=path(row)
    _,d=read(p)
    _,parent=read(source(PREV[i]))
    base=load(i)
    gate=take(parent,'gate')
    judge=take(d,'new')
    episodes=[trial(row['seed'],rep,k,base,gate,judge) for k in MODES for rep in range(8)]
    # For skipped searches store zero-padding only for absent diagnostic tensors.
    keys={k:v for item in episodes for k,v in item.items()}
    return dict(**row,sha256=digest(p),modes=list(MODES),reps=8),{
        k:np.stack([item.get(k,np.zeros_like(v)) for item in episodes]) for k,v in keys.items()}

def score(dest):
    rows,details=[],[]
    for row in ROWS:
        meta,d=read(path(row,'weak'))
        assert meta['sha256']==digest(path(row))
        g=d['forced']-.5
        use=g>COST
        metrics=dict(search=(d['request']>=.5).astype(int),alignment=abs((d['w']*d['probe']).sum(1)),
                     forced=d['forced'],useful=use.astype(int))
        for name in ('old','new'):
            accept=d[name]>=.5
            metrics.update({name:accept.astype(int),name+'_use':(accept&use).astype(int),
                            name+'_waste':(accept&~use).astype(int),name+'_expected':.5+g*accept,
                            name+'_observed':d[name+'_bit'].mean(1),name+'_net':(g-COST)*accept})
        r=dict(row)
        for i,k in enumerate(MODES):
            ids=slice(i*8,(i+1)*8)
            r.update({k+'_'+key:v[ids].mean() for key,v in metrics.items()})
            for rep in range(8):
                details.append(dict(**row,mode=k,rep=rep,**{key:v[8*i+rep] for key,v in metrics.items()}))
        rows.append(r)
    summarize(rows,dest,'weak_')
    write(dest/'weak_episodes.csv',details)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='score':
        score(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
    else:
        i=int(sys.argv[2])
        file=path(ROWS[i],'weak')
        if mode=='fit': assert not file.exists()
        meta,d=run(i)
        if mode=='fit': save(file,meta,d)
        else: assert mode=='verify'
        saved,arrays=read(file)
        assert meta==saved
        same(d,arrays)
        print(i,ROWS[i]['seed'],digest(file),'OK')
