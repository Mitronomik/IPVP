from common import *
def checks():
    assert units(np.ones(9,dtype=bool),np.arange(9))==-18
    np.testing.assert_array_equal(features()[0,9,9,0],[0,0,0,0,0,1])
    np.testing.assert_array_equal(features()[1,8,2,32],[1,1,1,-.5,1,-1])
    a=np.full((1,2,100,33),-1.)
    a[:,:,99,7]=1
    a[:,:,69,:]=1
    k=np.full((3,H),6,'i1')
    b=rollout(a,k,np.array([0,0,1]),np.array([True,False,False]))[0]
    assert np.array_equal(np.flatnonzero(b[0]),[7,8])
    assert np.array_equal(np.flatnonzero(b[1]),np.arange(7,128,8))
    assert np.array_equal(b[1],b[2])
    u=np.full((2,H,8),.6)
    y=trials(u,[128,88])
    assert not y[0].any() and not y[1,:88].any() and (y[1,88:]==8).all()
    z=gen(1,99).normal(size=(3,65));q=lut(z)
    for i,par in enumerate(z):
        ref=np.tanh(features()@par[:48].reshape(6,8)+par[48:56])@par[56:64]+par[64]
        np.testing.assert_allclose(q[i],ref.reshape(2,100,33),rtol=0,atol=1e-13)
    print('Synthetic checks OK')
if __name__=='__main__':checks()
