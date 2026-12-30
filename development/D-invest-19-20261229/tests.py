from operators17 import *
x=np.array([[34,34,34,4,0,1,34],[1,1,1,0,33,34,1],[32,33,34,2,17,1,2],[4,2,1,0,13,16,16]])
check(lut(np.stack(list(map(compile_net,x)))),x)
assert list(choose(np.arange(10),np.array([[0,0]]*5+[[1,1]]*3+[[2,2],[3,3]])))==[0,1,2,3,5,8,9,4]
print('Compiler boundary cases, ties and diverse fill OK')
from search import *
# Only synthetic data and separate streams. Fake previous rank tests the split and local parents.
x=np.tile([1,34,2,2,13,16,1],(64,1))
x[:,0]=np.arange(64)%33+1
prev=dict(rank=np.arange(63,-1,-1),genes=x)
for a in METHODS:
    for n in (5,6):
        w=after([prev],a,n,np.full((80,H),4,'i1'),stream(0,8),stream(0,9))
        r=w['parent']
        if n==5 or a=='S':assert np.all(r==63)
        elif a=='M':assert list(r[::16])==[15,31,47,63]
        else:
            assert list(r[:48:12])==[11,23,35,47]
            assert np.all(r[48:]!=w['other'][48:])
            for j in range(48,64):
                assert np.array_equal(w['genes'][j],np.where(w['mask'][j],x[r[j]],x[w['other'][j]]))
print('Synthetic split, line isolation and both parent masks OK')
