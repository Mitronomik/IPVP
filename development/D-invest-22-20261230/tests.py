from allocate import *
from common import units,rollout
x=bank(0,4,set());w,g=compile_all(x)
ar,obs=sample(0,2,10,g)
for j in range(4):
    a=ar['k'][j]
    for ch in range(2):
        buys=rollout(lut(w[j]),a,ch,ch==0)
        assert np.array_equal(np.packbits(buys,axis=-1),ar['bits'][j,:,ch])
        assert np.array_equal(units(buys,a),obs[j,:,ch,:,:,0].sum(-1))
assert inputs(obs).shape==(4,6,36)
assert np.allclose(inputs(obs),inputs(obs[:,:,:,::-1]))
assert (fallback(np.array([[.4,.9,-1]]),np.ones((1,3)),np.ones((1,3),bool))==[.9,.4,.9]).all()
for k in (5,63):
    ids=np.arange(k*4).reshape(4,k)
    v=np.full((9,4*k),-1.);f=np.zeros((*v.shape,36));f[:,:,0]=1/(10+np.arange(9)[:,None]*5)
    net=read('G11')
    for mode in POL:
        r=route(ids,v,f,net,mode,rep if mode=='Replay' else None)
        if mode=='N':rep=np.roll(r['ranks'],2,axis=0)
        assert (r['final']==-1).all()
        exp=0 if mode in ('Now','Zero') else (min(k,8) if mode in ('N','Greedy','Replay') else 8)
        assert (r['paid'].sum(1)==exp).all()
    # Changing the next response or all later responses cannot influence the current query.
    v=np.cos(v*np.arange(v.size).reshape(v.shape))
    r=route(ids,v,f,net,'N')
    for u in range(8):
        alt=v.copy();alt[u+1:]=777
        altf=f.copy();altf[u+1:]=777
        altpath=route(ids,alt,altf,net,'N')
        assert np.array_equal(r['pick'][:,:u+1],altpath['pick'][:,:u+1])
print('Synthetic timing, payments, profile axes, fallback, eight-step budget, exhaustion, pruning and future blindness OK')
