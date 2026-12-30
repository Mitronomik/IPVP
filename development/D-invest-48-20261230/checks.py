from evaluate import *
check()
# Hand-constructed features, no experimental tapes.
t=theta(101)
x=np.sin(np.arange(90)).reshape(5,18)
ch=np.array([0,1,1,0,1]);adv=np.array([.5,-1.5,0.,0.,.5])
p,f=gate(t,x)
def val(v):
    y=gate(v,x)[0]
    return np.mean(np.log(np.where(ch,y,1-y))*adv)
g=gradient(t,x,f,p,ch,adv)
err=max(abs((val(t+e)-val(t-e))/2e-5-z) for z,e in zip(g,np.eye(321)*1e-5))
print('321 derivatives, max error',err);assert err<1e-8
assert not gradient(t,x,f,p,ch,adv*0).any()
for a,s in itertools.product(ARMS,SEEDS):
    operands(a,s)
    rd=read('readers')['id'+str(s)]
    _,_,x,y,i=np.indices(rd.shape)
    np.testing.assert_array_equal(rd,np.where(i,y,x))
print('Frozen cores, critics and reader truth tables OK')
for u in [0,1]:
    f,i=update(np.int64(1),np.int64(1),np.array([0,1]),np.array([u,u]))
    assert list(f)==([1,9] if not u else [19,11]) and list(i)==list(reversed(f))
assert 19**12*9<2**63
print('Likelihood updates and integer capacity OK')
