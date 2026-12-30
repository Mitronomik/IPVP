from net import *
from common import rollout,units
x=bank(0,4,set());w,g=compile_all(x)
ar,obs=sample(0,2,10,g)
for j in range(4):
    a=ar['k'][j]
    for c in range(2):
        z=rollout(lut(w[j]),a,c,c==0)
        assert np.array_equal(np.packbits(z,axis=-1),ar['bits'][j,:,c])
        assert np.array_equal(units(z,a),obs[j,:,c,:,:,0].sum(-1))
assert features(obs).shape==(4,6,33)
assert np.allclose(features(obs),features(obs[:,:,:,::-1]))
assert np.allclose(rawtotal(obs)/400,money(obs))
l,strict,u=candidate_data(np.zeros_like(obs),np.ones((4,6)))
assert not strict.any() and not l.any()
print('Synthetic neural choices, rewards, dimensions, permutation, strict ties OK')
