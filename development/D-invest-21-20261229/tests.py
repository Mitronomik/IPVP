from design import *
from common import units,rollout
x=bank(0,4,set());w,g=compile_all(x)
ar,obs=sample(0,2,10,g)
for j in range(4):
    a=ar['k'][j]
    for ch in range(2):
        z=rollout(lut(w[j]),a,ch,ch==0)
        assert np.array_equal(np.packbits(z,axis=-1),ar['bits'][j,:,ch])
        assert np.array_equal(units(z,a),obs[j,:,ch,:,:,0].sum(-1))
assert features(obs).shape==(4,6,33)
assert np.allclose(features(obs),features(obs[:,:,:,::-1]))
assert np.allclose(rawtotal(obs)/400,money(obs))
f=np.zeros((80,2,10,4,2),'i2')
f[:,0,0,0,0]=-1
lay=layouts(0,10,f,np.where(np.arange(80)>69,1,-1))
for k in SIZES:
    a=panel(f,lay[f'ids10_{k}'])
    p=plans(a)
    for s in SEEDS:
        predicted=p[f'new{s}_pred'][:,1:]
        assert np.array_equal(p[f'new{s}_chall'],1+predicted.argmax(1))
        assert (np.ptp(predicted,axis=1)<1e-14).all()
        if k==1:assert (p[f'new{s}_chall']==1).all()
        assert p[f'new{s}_pred'].shape==(20,k+1)
print('Payments, rollout, matched control, ranking and dimensions OK')
base=obs.reshape(24,2,10,4,2)
extended=np.concatenate([base,np.full((24,2,70,4,2),123,'i2')],2)
ids=np.array([[[1],[2]]])
assert panel(extended[:,:,:10],ids).shape==(2,2,2,10,4,2)
assert np.array_equal(panel(extended[:,:,:10],ids),panel(base,ids))
assert panel(extended[:,:,:80],ids).shape==(2,2,2,80,4,2)
print('Axis check OK')
