"""Post-result population calculation for the specified generator, using saved greedy Rel trees.
No training or model evaluation. Do not count these derived policies as agents."""
from core import *
from math import comb
from itertools import product
tree=read('tree');w=tree['reward']
policies={'follow':np.zeros((2048,12),int)}
policies['switch']=np.column_stack([np.zeros(2048,int),np.cumsum(1-w,axis=1)%2])
for name in ['restart','keep']:
    op=np.zeros((2048,12),int)
    odds=np.full(2048,3.)
    for t in range(11):
        lr=np.where(w[:,t],19/11,1/9)
        odds*=np.where(op[:,t],1/lr,lr)
        if name=='restart' and t%3==2:odds[:]=3.
        op[:,t+1]=odds<1
    policies[name]=op
for k in tree:
    if k!='reward':policies[k]=tree[k].argmax(2)
# For an individual trajectory in a batch with K high types, the four
# group labels after independent permutations are iid given K.
p=np.arange(129)/128
pk=np.array([comb(128,i)*.75**i*.25**(128-i) for i in range(129)])
data=[];res=[]
for name,op in policies.items():
    for t in range(12):
        h=op[:,t].reshape(2**t,-1)
        assert np.all(h==h[:,0:1])
    totals=np.zeros((2,12));mass=np.zeros(2)
    for path in product([0,1],repeat=4):
        k=sum(path)
        freq=np.array([.75*(k==4)+.25*(k==0),pk@(p**k*(1-p)**(4-k))])
        rate=np.repeat(np.where(path,.9,.1),3)
        hit=np.where(op,1-rate,rate)
        pr=.5+.5*hit[:,:11]
        prob=np.where(w,pr,1-pr).prod(1)
        assert abs(prob.sum()-1)<1e-12
        acc=prob@hit
        totals+=freq[:,None]*acc;mass+=freq
        data.append(dict(policy=name,path=''.join('H' if i else 'L' for i in path),
                         static=freq[0],change=freq[1],**{f't{i}':v for i,v in enumerate(acc)}))
    np.testing.assert_allclose(mass,1)
    for mode,x in zip(['Static','Change'],totals):
        res.append(dict(policy=name,training_law=mode,average=x.mean(),
                        discounted=(x@(.92**np.arange(12)))/(.92**np.arange(12)).sum(),
                        **{f't{i}':v for i,v in enumerate(x)}))
write('incentive_paths',data);write('incentive',res)
