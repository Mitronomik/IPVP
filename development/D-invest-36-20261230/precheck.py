"""Small deterministic fixtures, no selected model weights or exam draws."""
from score36 import *
from exam36 import alternatives,play
t={k:np.zeros((64,32),dtype='i1') for k in ['p','bit','z','noise']}
t['bit']+=1
t['p'][1::2]=1
t['fake']=np.zeros((64,32,3),bool)
for k,v in zip(('tau','early','late'),(16,12,32)):t[k]=np.full(32,v,dtype='i1')
for panel in PANELS:
    env=prev.environment(t,panel);p,m,y,a,live=env
    alt=alternatives(env)
    flat=tuple(z.reshape(T,-1,4) if z.ndim==5 else z.reshape(T,-1) for z in env)
    w=base.restore(np.zeros(821))
    for mode in MODES:
        codes=play(flat,w,mode)
        assert np.array_equal(codes%4,alt[2 if mode=='P' else 1].reshape(T,-1))
    v=[profile(env,t,panel,r,y[...,:3].mean(-1)/10)[0] for r in alt]
    assert v[-1]['live']==1 and v[0]['no_paid']==1 and v[0]['quality']==0
    assert v[2]['buy']==.5 and abs(v[2]['quality']-1/3)<1e-10
    assert all(v[-1][k]==1 for k in v[-1] if k.startswith('route'))
    assert v[1]['paired']==0 and v[-1]['paired']==1
    print(panel,'OK')
