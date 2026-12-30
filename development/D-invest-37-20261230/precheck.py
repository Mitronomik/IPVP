from score import *
# Logical fixtures only.
w=restore(np.zeros(952))
for arm in ARMS:
    z=scripted(w,arm,'own')
    assert scripted_metrics(z)['early_paired6']==0 and scripted_metrics(z)['early_joint7']==0
    for j,(a,b,c) in enumerate(PERM):
        z[j,0,0,:,b]=1;z[j,1,0,:,a]=1;z[j,:2,1,1,c]=1
    assert scripted_metrics(z)['early_paired6']==1 and scripted_metrics(z)['early_joint7']==1
n=64*6*4
stable=np.broadcast_to((np.arange(4)==0)[None,:,None],(6,4,64)).ravel()
live=np.broadcast_to(PERM[None,:,0,None,None],(12,6,4,64)).reshape(12,n)
pay=np.ones((12,n,3),int)
for ref in REFS:
    code,q=reference(ref,stable,live,pay)
    sumry=summarize(code,live.reshape(code.shape))
    assert np.isfinite(list(sumry.values())).all()
    assert np.isclose(sumry['end_mean'],1 if ref=='oracle' else 1/3)
    if ref.startswith('bayes'):
        assert np.allclose(q[1][0],[.5,.25,.25])
        if ref=='bayesCue':assert np.allclose(q[6][64],1/3)
        else:assert np.allclose(q[6][64],.5*np.array([64,1,1])/66+1/6)
print('probes, interface and posterior fixtures OK')
