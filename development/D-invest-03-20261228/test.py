import numpy as np
from simulator import *
from adapt import update
import csv
validate()
rows=list(csv.DictReader(open(root/'results/focus.csv')))
for seed in seeds:
    x,y,law=prepare(seed)
    assert np.all(np.diff(y)<0)
    label=next(r for r in rows if r['agent']=='full'+str(seed) and r['id']=='1742')
    costs=(law*np.arange(9)).sum(axis=(2,3,4))
    np.testing.assert_allclose(costs[0],[float(label[k]) for k in ['first_A_loss','first_B_loss']],rtol=0,atol=2e-14)
    np.testing.assert_allclose(law[:,:,1].sum(axis=(2,3)),np.tile([.27,.30],(3,1)),rtol=0,atol=2e-14)
    print(seed,costs[:,0]-costs[:,1])
    p=1/(1+np.exp(-x))
    for mode in ('direct','critic','early'):
        h=(N*np.c_[1-p,p])[:,:,None,None,None]*law[0]
        # check exactly matched integer fixture separately, expectations for direct
        if mode=='direct':
            grad,_=update(h,mode,np.zeros((2,2)),p,None)
            def value(z):return np.mean((train+costs[0,1]-costs[0,0])/(1+np.exp(-x-z)))
            assert abs(grad*max(.005,np.mean(p*(1-p)))-(value(1e-5)-value(-1e-5))/2e-5)<1e-10
    for flip in [False,True]:
        h=np.zeros((K,2,2,8,9),int)
        h[:,0,0,1,int(flip)]=N//2
        h[:,1,0,1,int(not flip)]=N//2
        for mode in ('critic','direct','early'):
            grad,_=update(h,mode,np.zeros((2,2)),np.full(K,.5),None)
            assert abs(grad-(.04 if mode=='early' else .04+1-2*flip))<1e-13
print('Binds prior start values. Derivative, first risk and symmetric fixture checks OK.')
