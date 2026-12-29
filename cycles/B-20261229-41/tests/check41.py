"""Reconstruct responses, common prefixes, and each eligible replay from saved trials."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run41 import ROOT,read,COHORT,SCENES,ARMS,T,N,W,P40,np,decide,expit

def audit(row):
    seed=row['seed']
    g=int(row['g'])
    h,d=read(ROOT/f'artifacts/reject_{seed}.zip')
    assert h['row']==row and h['scenes']==SCENES and h['arms']==ARMS
    net={k:d[k] for k in ('u','b','v','d')}
    _,prev=read(P40/f'artifacts/memory_{seed}.zip')
    a,b,c=d['abc'].T
    s,r=d['s'],d['r']
    assert np.all((s>=3)&(s<=8)&(r-s>=22)&(r-s<=30))
    assert np.all((a!=b)&(a!=c)&(b!=c))
    j=np.arange(T)
    ix=np.arange(N)
    logs=np.stack([d['log_'+k.lower()] for k in SCENES])
    ac,y=logs%16,logs//16
    assert ac.shape==(5,5,N,T) and ac.max()<g and y.max()<=1
    assert np.all((logs==logs[:1])|(j>=r[:,None]))
    assert np.all((ac==ac[:1])|(j>r[:,None]))
    assert np.all((logs[:,3]==logs[:,0])|(j>=r[:,None]))
    for k,last in enumerate([a,c,b,a,c]):
        target=np.where(j<r[:,None],np.where(j<s[:,None],a[:,None],b[:,None]),last[:,None])
        assert np.array_equal(target,d['loc'][k%3])
        z=d['tape'][ix[:,None],j,ac[k]]
        expected=(z==2)|((z==1)&(ac[k]==target))
        if k>=3:
            at=(ac[k]==a[:,None])&(j>=r[:,None])
            expected[at&(at.cumsum(-1)==1)]=k==4
        assert np.array_equal(y[k],expected)
        if k:
            # Differences in actions require some earlier difference in observed bits.
            base=0 if k<3 else k-3
            diff=(y[k]!=y[base]).astype(int)
            assert np.all((ac[k]==ac[base])|(diff.cumsum(2)>diff))
    different=(ac[0]==a[:,None])|(ac[0]==c[:,None])
    attempted=(different&(j>=r[:,None])).astype(int)
    assert np.all((ac[0]==ac[1])|(attempted.cumsum(-1)>attempted))
    for i,arm in enumerate(ARMS):
        tried=(ac[1,i]==a[:,None])&(j>=r[:,None])&(j<r[:,None]+8)
        valid=tried.any(1)
        choose=ix[valid]
        f=tried.argmax(1)[choose]
        twin=d['twins'][i]
        assert (twin[~valid]==-1).all()
        assert np.array_equal(twin[choose,y[1,i,choose,f],0],ac[1,i,choose,f+1])
        features=ac[1,i,choose[:,None],f[:,None]+np.arange(1-W,1)]
        answers=y[1,i,choose[:,None],f[:,None]+np.arange(1-W,1)]
        m=d['memory'][choose].copy()
        if arm in ('cut','zero'):
            m.fill(0)
        for bit in (0,1):
            answers[:,-1]=bit
            action,z=decide(net,prev,arm,features,answers,m)
            assert np.array_equal(action,twin[choose,bit,0])
            if z is not None:
                assert np.allclose(expit(z[np.arange(len(choose)),a[choose]]),twin[choose,bit,1],rtol=0,atol=1e-14)
    return f'{seed} ok'

if __name__=='__main__':
    for row in COHORT:
        print(audit(row))
