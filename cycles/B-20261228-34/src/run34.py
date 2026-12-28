"""Rebuild the archived B33A action log. No new outcomes during candidate construction."""
import sys
import numpy as np
from family34 import ROWS,PREV,path,source,read,save,same,digest,load,MODES,world,A,B,C,D,E,N,unit,assign
from method34 import train,basis,sums,extract
from compare34 import compare,NAMES

def trial(i,j,base,prior,nets,boost):
    seed=ROWS[i]['seed']
    parent=ROWS[i]['parent']
    rep=j%8
    label=MODES[j//8]
    mode=label[-1]
    strength=.048 if label.startswith('weak') else .4
    x,a,h,w,rot,_,_=world(parent,rep,False,mode,base)
    extra,_,eh,_,erot,_,_=world(parent+50000000,rep,False,mode,base)
    extra=extra[:6144].copy()
    extra[:,-6:]=extra[:,-6:]@erot.T@rot
    np.testing.assert_array_equal(prior['h'][j],h)
    np.testing.assert_array_equal(prior['w'][j],w)
    assert prior['request'][j]>=.5
    rng=np.random.default_rng([parent,rep,0,321])
    rng.integers(1,2**31,size=3)
    scout=unit(rng.normal(size=(B-A,7)))
    rng.normal(size=(2,7))
    cal=unit(rng.normal(size=(D-C,7)))
    v=np.vstack([scout,np.broadcast_to(prior['probe'][j],(C-B,7)),cal])
    y=np.r_[prior['scout_bit'][j],prior['probe_bit'][j],prior['calibration'][j]]
    u=np.random.default_rng([parent,rep,333]).random(N)
    np.testing.assert_array_equal(y,u[A:D]<.5+strength*h[A:D]*(v@w))
    z=basis(x[A:D,-6:])
    mixed=np.random.default_rng([seed,rep,342]).permutation(y)
    stat=sums(z,v,y,mixed)
    params=extract(stat)
    check=np.vstack([x[D:E],extra,x[E:N]])
    net={k:prior['group_'+k][j] for k in ('w','b','v','c','level')}
    g=assign(net,check)
    np.testing.assert_array_equal(g,np.r_[prior['groups'][j,1536:2048],prior['extra_groups'][j],prior['groups'][j,2048:]])
    old=unit(prior['table'][j,:,1:])[g]
    truth=np.r_[h[D:E],eh[:6144],h[E:N]]
    log=compare(seed,rep,check[:,-6:],old,params,truth,w,strength,nets,boost)
    np.testing.assert_allclose(log['expected'][1],prior['forced'][j],rtol=0,atol=2.e-13)
    return dict(**log,stat=stat,params=params,previous=prior['new'][j],old_value=prior['forced'][j])

def run(i):
    row=ROWS[i]
    p=source(PREV[i],'weak')
    meta,d=read(p)
    assert meta['modes']==list(MODES) and meta['seed']==row['parent']
    base=load(i)
    nets,logs=train(row['seed'])
    trials={}
    for j in [*range(24,40),*range(24)]:
        replacement=trials[j+16]['rates'][1] if 8<=j<24 else None
        trials[j]=trial(i,j,base,d,nets,replacement)
    logs.update({k:np.stack([trials[j][k] for j in range(40)]) for k in trials[0]})
    return dict(**row,sha256=digest(p),modes=list(MODES),methods=list(NAMES),reps=8),logs

def execute(run,kind):
    mode,index=sys.argv[1:]
    i=int(index)
    target=path(ROWS[i],kind)
    if mode=='fit': assert not target.exists()
    meta,d=run(i)
    if mode=='fit': save(target,meta,d)
    else: assert mode=='verify'
    saved,arrays=read(target)
    assert meta==saved
    same(d,arrays)
    print(i,ROWS[i]['seed'],digest(target),'OK')

if __name__=='__main__': execute(run,'choice')
