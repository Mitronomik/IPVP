import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from independent import *
def verify(i,rows):
    g=10300000+101*i;base=10200000+101*i
    with zipfile.ZipFile(f'../artifacts/learn_{base}.zip') as z:
        m=params(z,'adapt/2000','WbUuAaVv')
        p=arr(z,'image/forecast').astype(float)
    err=0.;flips=0
    with zipfile.ZipFile(f'artifacts/recovery_{g}.zip') as z, zipfile.ZipFile(f'../artifacts/test_{base}.zip') as r:
        ids=arr(z,'images');u=arr(z,'uniform')
        for reg in ('persist','reverse'):
            score=[]
            for past in ('H','M'):
                pre=past+'/'+reg+'/'
                old=arr(r,'past/code')
                h=arr(r,past+'/state').astype(float)
                bad=int(past=='H') if reg=='persist' else int(past=='M')
                v=arr(z,pre+'outputs');y=arr(z,pre+'actual')
                rates=np.full(2,.98);rates[bad]=.50
                right=(u<rates[ids//8])
                assert np.array_equal(right,(ids%2==y))
                local=[]
                for t in range(65):
                    if t in [0,4,8,16,24,32,48,64]:
                        k=len(local)
                        pred=ask(m,h,p)
                        err=max(err,abs(v[k]-pred).max())
                        flips+=int(((v[k]>.5)!=(pred>.5)).sum())
                        estimates=np.where((p>.5)[None,:,None],pred,1-pred)
                        points=[weighted(a,rates[j])[0] for j,a in enumerate(np.split(estimates,2,axis=1))]
                        local.append(np.mean(points))
                        levels=np.vstack([old//2,ids[:t]//8])
                        ok=np.vstack([old%2==arr(r,'past/'+past),right[:t]])
                        for key,window in [('rolling',24),('cumulative',t+24)]:
                            ref=arr(z,pre+key)[k]
                            for j in (0,1):
                                seen=(levels[-window:]==j)
                                assert np.array_equal(ref[:,j],5*(seen&ok[-window:]).sum(0)<=4*seen.sum(0))
                    if t<64:
                        h=cell(m,h,np.column_stack([percept(p[ids[t]]),y[t].astype(float)*2-1]))
                score.append(local)
            assert np.allclose(np.mean(score,0),[float(x['learned']) for x in rows if x['regime']==reg and int(x['seed'])==g],atol=1.e-10,rtol=0.)
    assert err<1.e-5 and flips==0
    print(g,'max_error',err,'different_decisions',flips)
if __name__=='__main__':
    with open('results/trajectory.csv') as f:rows=list(csv.DictReader(f))
    for j in range(16):verify(j,rows)
