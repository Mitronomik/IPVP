"""Fresh worlds with nested context streams. The old branch changes its fixed probe as data grow."""
import numpy as np
from family34 import ROWS,path,load,digest,read,unit,assign
from method34 import basis,sums,extract
from compare34 import NAMES,compare
from run34 import execute
from method import learn,synthesize,calibrate
from learner import fit,features
from agent import old_q
from run29 import view,draw

LEVELS=(1,4,16,32)
KINDS=('X','weakL','weakP')
LENGTH=6144*max(LEVELS)

def panel(seed,rep,base):
    arm,parent=base[:2]
    rng=np.random.default_rng([seed,rep,343])
    n=LENGTH+7680
    idx=rng.integers(3,size=n)
    sensors=view(draw(rng,n),idx,rng.choice([-1,1],n),np.full(n,arm),arm)
    prev=old_q(parent,sensors).argmax(1)
    raw=rng.normal(size=(n,6))
    rot,tri=np.linalg.qr(rng.normal(size=(6,6)))
    rot*=np.sign(np.diag(tri))
    x=features(sensors,prev,raw@rot)
    truth=np.stack([np.sign(raw[:,0]),np.sign(raw[:,0]),np.sign(raw[:,0]*raw[:,1])]).astype(np.int8)
    w=unit(np.r_[0.,rng.normal(size=6)])
    v=unit(rng.normal(size=(LENGTH,7)))
    unif=rng.random(LENGTH)
    return x,truth,w,rot,v,unif

def repeat(seed,rep,base,nets):
    x,truth,axis,rot,v,coin=panel(seed,rep,base)
    check=x[LENGTH:]
    z=basis(x[:LENGTH,-6:])
    keys=np.random.default_rng([seed,rep,344])
    init,group=keys.integers(1,2**31,size=2)
    start=unit(keys.normal(size=7))
    records=[]
    data=dict(rotation=rot,axis=axis)
    for k,name in enumerate(KINDS):
        h=truth[k]
        w=axis if k else np.zeros(7)
        bits=(coin<.5+.048*h[:LENGTH]*(v@w)).astype(np.int8)
        data[name+'_bits']=np.packbits(bits)
        for level in LEVELS:
            n=level*6144
            a,b=n//2,3*n//4
            scout=learn(int(init),x[:a],v[:a],bits[:a])
            route=synthesize(scout,x[:a],start)
            probe=route[-1]
            y=(coin[a:b]<.5+.048*h[a:b]*(probe@w)).astype(np.int8)
            data[name+str(level)+'_fixed']=np.packbits(y)
            end=a+1024*level
            net,curve=fit(np.random.default_rng(group),x[a:end],y[:1024*level])
            table=calibrate(assign(net,x[b:n]),v[b:n],bits[b:n])
            old=unit(table[:,1:])[assign(net,check)]
            log=dict(route=route,table=table,curve=curve,
                     **{'scout_'+label:value for label,value in scout.items()},
                     **{'group_'+label:value for label,value in net.items()})
            permutation=np.random.default_rng([seed,rep,level,345]).permutation(n)
            for tag in ('common','uniform'):
                actions,outcomes=v[:n],bits[:n]
                if tag=='common':
                    actions=actions.copy()
                    outcomes=outcomes.copy()
                    actions[a:b]=probe
                    outcomes[a:b]=y
                stat=sums(z[:n],actions,outcomes,outcomes[permutation])
                params=extract(stat)
                info=compare(seed,rep,check[:,-6:],old,params,h[LENGTH:],w,.048,nets)
                info.update(stat=stat,params=params)
                log.update({tag+'_'+key:value for key,value in info.items()})
            records.append(log)
    data.update({k:np.stack([t[k] for t in records]) for k in records[0]})
    return data

def run(i):
    row=ROWS[i]
    p=path(row)
    _,d=read(p)
    nets=[{k:d[key+'_'+k] for k in ('w','b','v','c')} for key in ('true','sham')]
    base=load(i)
    runs=[repeat(row['seed'],rep,base,nets) for rep in range(8)]
    return dict(**row,sha256=digest(p),modes=list(KINDS),levels=list(LEVELS),reps=8,
                methods=list(NAMES)),{k:np.stack([t[k] for t in runs]) for k in runs[0]}

if __name__=='__main__': execute(run,'scale')
