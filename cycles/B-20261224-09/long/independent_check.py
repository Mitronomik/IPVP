"""Reconstruct choices and delayed paired decisions for both extensions without using training code."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from independent import *
def verify(g,rows):
    parent=9200000+(g-9300000)
    with zipfile.ZipFile(f'../artifacts/learn_{parent}.zip') as old:
        p=weights(old,'plan/2400','AaBbCc')
    with zipfile.ZipFile(f'artifacts/fit_{g}.zip') as z, zipfile.ZipFile(f'artifacts/delay_{g}.zip') as r:
        val=lambda k:data(z,k).astype(int)
        s=val('env/sign')
        y=np.stack([1-s,s])
        l=val('env/left');v=val('env/right');n=len(s)
        ids=np.arange(n)
        for tag in ('early','late'):
            m=weights(z,tag+'/net/320','WbUuPp')
            rec=rows[g,tag]
            base=tag+'/weak/'
            h=np.zeros((n,24))
            for _ in range(4):h=cell(m,h,s)
            estimates=rate(p,pred(m,h)[:,:2],l,v)
            use=estimates.max(1)>.035
            ix=np.where(estimates==estimates.max(1)[:,None],val('env/rank'),10).argmin(1)
            assert np.array_equal(use,val(base+'act'))
            assert np.array_equal(ix,val(base+'top'))
            assert np.array_equal(np.where(use,l[ids,ix//3],255),val(base+'free/cmd')[0])
            assert np.array_equal(np.where(use,v[ids,ix%3],255),val(base+'free/cmd')[1])
            hs=[]
            for arm in ['free','oracle']:
                for obs in val(base+arm+'/obs'):
                    h2=h.copy()
                    for u in obs:h2=cell(m,h2,u)
                    hs.append(h2)
            h=np.vstack(hs)
            noise=val('env/noise')
            err=0.;flips=0
            for t in range(1025):
                if t:h=cell(m,h,np.tile(noise[t-1],4))
                if t not in (0,8,64,256,1024):continue
                q=pred(m,h).reshape(2,2,n,3)
                ref=data(r,f'{tag}/forecast/{t}')[:2]
                err=max(err,abs(q-ref).max())
                flips+=int(((q>.5)!=(ref>.5)).sum())
                ok=((q[:,:,:,1]>.5)==y).all(1)
                if t==0:
                    before=ok[0]
                    assert before.mean()==float(rec['solved'])
                if t==256:
                    assert ok[0].mean()==float(rec['delayed'])
                    assert ok[1].mean()==float(rec['oracle'])
                    if before.any():assert abs(ok[0,before].mean()-float(rec['retention']))<1e-10
            print(g,tag,err,flips,flush=True)
if __name__=='__main__':
    with open('results/criteria.csv') as f:rows={(int(x['seed']),x['condition']):x for x in csv.DictReader(f)}
    for j in range(16):verify(9300000+101*j,rows)
