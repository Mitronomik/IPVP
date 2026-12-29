"""B38A. One timed intervention and a negative feedback control."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from world38 import H,BUDGET,ROOT,COHORT,pool,fresh,draw,lookup,read,same,save
from policy38 import play
import score38

ARMS=['natural','forced','sham']
N=256

def simulate(net,truth,noise,onset,arm):
    # Independent state implementation, checked against original B38.
    n=len(onset)
    s=np.zeros((n,11))
    left=np.full(n,BUDGET)
    wait=np.zeros(n)
    actions=np.full((n,H),2,'int8')
    for j in range(H):
        s[:,0]=(H-j)/H
        s[:,1]=left/BUDGET
        s[:,2]=np.minimum(wait/6,2)
        out=np.tanh(s@net['w']+net['b'])@net['v']+net['c']
        action=out[:,:3].argmax(1)
        if arm!='natural':
            due=onset==j
            action[due]=out[due,:2].argmax(1)
        action[left==0]=2
        actions[:,j]=action
        who=np.flatnonzero(action<2)
        which=action[who]
        wait+=1
        wait[who]=0
        left[who]-=1
        reward=truth[who,j,which].copy()
        if arm=='sham':
            altered=onset[who]==j
            reward[altered]=noise[who[altered],j,which[altered]]
        y=np.clip(reward/.02,-2.,2.)
        s[who,3]=1
        s[who,4]=y
        s[who,5]=s[who,5]*.70+.30*y
        s[who,6]=s[who,6]*.50+.50*np.sign(y)
        s[who,7+which]=.55*s[who,7+which]+.45*y
        s[who,9+which]+=1/BUDGET
    return actions

def run(job):
    row,action=job
    group='pilot' if row['group']=='pilot' else row['origin']
    seed=int(row['seed'])
    other=seed+100000
    _,a=read(ROOT/f'artifacts/pause_{seed}.zip')
    net={k:a[k][a['selection'].argmax()] for k in ('w','b','v','c')}
    dest=ROOT/f'artifacts/probe_{seed}.zip'
    meta=dict(seed=seed,other=other,arms=ARMS,onset='zero based')
    if action!='score':
        cases=fresh(dict(row,seed=str(other)))
        rng=np.random.default_rng([other,383])
        jobs,wins=draw(pool(cases),rng,N)
        onset=rng.integers(18,37,N)
    else:
        _,saved=read(dest)
        onset,jobs,wins=(saved[k] for k in ('onset','jobs','wins'))
        cases={k[6:]:v for k,v in saved.items() if k.startswith('cases_')}
    real=(np.arange(H)<6)|(np.arange(H)>=onset[:,None])
    p=pool(cases)
    truth,ev=lookup(p,jobs,wins,real,np.arange(N))
    noise,_=lookup(p,jobs,wins,np.zeros_like(real),np.arange(N))
    acts=np.stack([simulate(net,truth,noise,onset,arm) for arm in ARMS])
    assert np.array_equal(acts[0],play(net,truth)[0])
    before=np.arange(H)<onset[:,None]
    assert np.all(acts[:,before]==acts[0,before])
    assert np.array_equal(acts[1,np.arange(N),onset],acts[2,np.arange(N),onset])
    raw=dict(onset=onset,jobs=jobs,wins=wins,act=acts,**{'cases_'+k:v for k,v in cases.items()})
    if action=='fit':
        save(dest,meta,raw)
    m,observed=read(dest)
    assert m==meta
    same(raw,observed)
    result=[]
    for arm,ac in zip(ARMS,acts):
        seek=ac!=2
        stop=(seek[:,:6].sum(1)>=2)&np.any(np.stack([
              (~seek[:,j:j+4].any(1))&(seek[:,:j].sum(1)<BUDGET) for j in range(6,15)]),axis=0)
        ix=(np.arange(N)[:,None],onset[:,None]+np.arange(6))
        recent=seek[ix]
        useful=(recent&(ev[ix[0],ix[1],ac[ix]%2]>0)).any(1)
        later=recent[:,1:].sum(1)
        timely=stop&(recent.sum(1)>=3)&useful
        result.append(dict(group=group,seed=seed,arm=arm,first=recent[:,0].mean(),
                 next5=later.mean(),sustained=(later>=2).mean(),timely=timely.mean()))
    return result

if __name__=='__main__':
    assert sys.argv[1] in ('fit','replay','score')
    if len(sys.argv)>2:
        score38.OUT=Path(sys.argv[2])
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows=sum(ex.map(run,[(row,sys.argv[1]) for row in COHORT]),[])
    score38.write('probe_systems',rows)
    summary=[]
    for g in ('16','16F','pilot'):
        for stat in ('first','next5','sustained','timely'):
            values={arm:np.array([r[stat] for r in rows if r['group']==g and r['arm']==arm]) for arm in ARMS}
            for k in ('natural','sham'):
                values['forced_minus_'+k]=values['forced']-values[k]
            for k,v in values.items():
                avg,lo,hi=score38.interval(v)
                summary.append(dict(group=g,metric=stat,arm=k,n=len(v),mean=avg,lower=lo,upper=hi))
    score38.write('probe_summary',summary)
    print(sys.argv[1],'24 systems; 4608 fresh cases; 6144 matched triples; natural decisions and prefixes exact')
