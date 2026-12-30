"""Exploratory after the primary readout. Exact behavioral equivalence in B and U."""
from search import *
out=[];allrows=[]
for a in 'BU':
    for s in SEEDS:
        key=a+str(s);z=read(key);scores=read('values'+key)['values'][:,:,0]
        seen={};idx=np.empty((15,64),int)
        for t,block in enumerate(z['gaps']):
            for i,(op,cl) in enumerate(block):
                # Empty -> one -> two, regardless of K on the first two buys.
                signature=[int(cl[99]),int(op[99])]
                if op[99]<H:
                    assert len(set(op[9:90:10]))==1
                    signature.append(int(op[9]))
                    if op[9]<H:signature+=op.reshape(10,10)[:9,:9].ravel().tolist()
                sig=tuple(signature)
                if sig not in seen:seen[sig]=64*t+i
                idx[t,i]=seen[sig]
                assert abs(scores[t,i]-scores.ravel()[idx[t,i]])<1e-10
            scope=slice(8,56)
            first=idx[t,scope]==(t*64+np.arange(8,56))
            out.append(dict(key=key,generation=t+1,new=int(first.sum()),
                        profitable=int((first & (scores[t,scope]>0)).sum())))
        allrows.append(idx)
save('first_appearance',keys=np.array([a+str(s) for a in 'BU' for s in SEEDS]),first=np.array(allrows))
write('new_behaviors',out)
for a in 'BU':
    for n in (2,11):
        q=[r for r in out if r['key'][0]==a and n<=r['generation']<n+5]
        num=sum(r['profitable'] for r in q);den=sum(r['new'] for r in q)
        print(a,n,num,den,num/den)
