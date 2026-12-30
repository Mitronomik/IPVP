"""Post-result challenge: second-largest disagreement. No changes to the protocol."""
import numpy as np,csv
def load(name):
    with np.load('raw/'+name+'.npz') as f: return dict(f)
rows=[]
for k in (0,4,6,8,10,'stale'):
    d=load(f'panel_{k}')
    count=d['h']@((np.arange(32)[:,None]>>np.array([1,2,3,4]))%2)
    a=np.argsort(-count,axis=1,kind='stable')[:,1]
    sel=(np.arange(len(a)),a)
    role=d['role'][sel]
    for s in (11,23,37):
        f=load(f'forecast_{s}_{10 if k=="stale" else k}')
        joint=f['joint'][sel]
        z=d['agree'][sel].astype(int)
        post=joint[np.arange(len(z)),1,z]/joint.sum(1)[np.arange(len(z)),z]
        rows.append(dict(case=k,seed=s,copy_family=(role==0).mean(),useful=(role==1).mean(),
            noise=(role==2).mean(),same_action=(a==f['query']).mean(),brier=((post-d['right'])**2).mean()))
with open('results/exploratory.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
