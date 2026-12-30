"""Prespecified generator calculation for the specified generator, using saved greedy Rel trees.
No training or model evaluation. Do not count these derived policies as agents."""
from core import *
from math import comb
from itertools import product
tree=read('tree');w=tree['reward']
policies={'follow':np.zeros((2048,12),int)}
policies['switch']=np.column_stack([np.zeros(2048,int),np.cumsum(1-w,axis=1)%2])
for name in ['restart50','keep50','restart75','keep75']:
    op=np.zeros((2048,12),int)
    base=1 if name.endswith('50') else 3
    high=np.full(2048,base,dtype=object);low=np.ones(2048,dtype=object)
    for t in range(11):
        h=np.where(op[:,t],11,19);l=30-h
        high*=np.where(w[:,t],h,20-h)
        low*=np.where(w[:,t],l,20-l)
        if name.startswith('restart') and t%3==2:
            high[:]=base;low[:]=1
        op[:,t+1]=high<low
    policies[name]=op
for k in tree:
    if k!='reward':policies[k]=tree[k].argmax(2)
# For an individual trajectory in a batch with K high types, the four
# group labels after independent permutations are iid given K.
p=np.arange(129)/128
pk=np.array([[comb(128,i)*q**i*(1-q)**(128-i) for i in range(129)] for q in [.75,.5]])
data=[];res=[]
for name,op in policies.items():
    for t in range(12):
        h=op[:,t].reshape(2**t,-1)
        assert np.all(h==h[:,0:1])
    totals=np.zeros((2,12));mass=np.zeros(2)
    for path in product([0,1],repeat=4):
        k=sum(path)
        freq=pk@(p**k*(1-p)**(4-k))
        rate=np.repeat(np.where(path,.9,.1),3)
        hit=np.where(op,1-rate,rate)
        pr=.5+.5*hit[:,:11]
        prob=np.where(w,pr,1-pr).prod(1)
        assert abs(prob.sum()-1)<1e-12
        acc=prob@hit
        totals+=freq[:,None]*acc;mass+=freq
        data.append(dict(policy=name,path=''.join('H' if i else 'L' for i in path),
                         prior75=freq[0],prior50=freq[1],**{f't{i}':v for i,v in enumerate(acc)}))
    np.testing.assert_allclose(mass,1)
    for mode,x in zip(['Prior75','Prior50'],totals):
        res.append(dict(policy=name,training_law=mode,average=x.mean(),
                        discounted=(x@(.92**np.arange(12)))/(.92**np.arange(12)).sum(),
                        **{f't{i}':v for i,v in enumerate(x)}))
write('incentive_paths',data);write('incentive',res)
