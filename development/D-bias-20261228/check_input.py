from exam import *
# Toy data only. Instrument parity, first probe and mirrored feedback.
g=np.random.default_rng(111)
d=world.draw(g,15,40,False)
d['coin']=np.ones_like(d['order'])
for k,l in [('B','C'),('BC','CB')]:
    np.testing.assert_array_equal(env(d,k)[1][:,:,[0,2,1]],env(d,l)[1])
    np.testing.assert_array_equal(env(d,k)[1][:,:,0],env(d,'dead')[1][:,:,0])
a=simple_rule(np.zeros((12,1),dtype='u1'),np.ones((12,1,3),dtype='u1'))
np.testing.assert_array_equal(a.ravel(),[0]*6+[1]*3+[2]*3)
print('Artificial examples: permutation and rule OK')
