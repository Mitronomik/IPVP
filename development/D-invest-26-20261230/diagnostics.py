"""Descriptive post-result analysis on the same Own-decision subsets for all predictors."""
from analyze import *
def main():
    report=[];allz=[]
    for b in BLOCK:
        h=read(f'lock{b}');o=read(f'out{b}')
        y=o['potential'][:,:2].mean(-1)
        p=h['score'][:,:,0:2].transpose(0,2,3,1)
        z=np.concatenate([y[...,None],p],axis=3).reshape(-1,5)
        allz.append(z)
    for name,z in [*zip(BLOCK,allz),('pooled',np.vstack(allz))]:
        for purchase in (0,1):
            t=z[(z[:,2]>0)==purchase];y=t[:,0]
            for i,method in enumerate(NAMES[:4]):
                p=t[:,i+1];d=p>0
                report.append(dict(block=name,own_buy=purchase,method=method,n=len(y),actual=avg(y),
                       forecast=avg(p),mse=avg((p-y)**2),paid=int(d.sum()),profit=int(((y>0)&d).sum()),
                       loss=int(((y<0)&d).sum()),net=avg(d*y)))
    write('own_subsets',report)
    for r in report[-8:]:print(r)
    for m in ['Own','Probe','Full']:
        subset=[r for r in rows('training') if r['method']==m]
        print(m,{k:sum(int(r[k]) for r in subset) for k in ('extra','bought','revealed')})
if __name__=='__main__':main()
