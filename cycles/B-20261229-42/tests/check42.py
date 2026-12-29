"""Audit raw records. Verify action order by replaying with altered future bits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run42 import (ROOT,P41,N,T,read,np,evaluate,COHORT,REGIMES,COSTS,SAMPLES,finder)

def audit(row):
    seed=row['seed']
    g=int(row['g'])
    h,d=read(ROOT/f'artifacts/confirm_{seed}.zip')
    assert h['row']==row and h['costs']==COSTS and h['regimes']==[list(v) for v in REGIMES]
    a,b,c=d['abc'].T
    prefix=d['prefix']
    s,r,f=d['s'],d['r'],d['first']
    ok=f>=0
    assert np.all((s>=3)&(s<=8)&(r-s>=22)&(r-s<=30))
    assert np.all((a!=b)&(a!=c)&(b!=c))
    j=np.arange(T)
    ix=np.arange(N)
    q=np.where(ok,f,r+7)
    assert np.all((prefix>=0)==(j<=q[:,None]))
    actions=np.maximum(prefix,0)%16
    assert actions.max()<g
    at=(actions==a[:,None])&(j>=r[:,None])&(prefix>=0)
    assert np.array_equal(at.sum(1),ok.astype(int))
    assert np.all(at[ok].argmax(1)==f[ok]) and np.all(f[ok]<r[ok]+8)
    target=np.where(j<s[:,None],a[:,None],np.where(j<r[:,None],b[:,None],-1))
    u=d['tape'][ix[:,None],j,actions]
    valid=prefix>=0
    assert np.array_equal(prefix[valid]//16,((u==2)|((target==actions)&(u==1))|at)[valid])
    _,base=read(P41/f'artifacts/reject_{seed}.zip')
    act=np.column_stack([d['warm_act'],actions])
    out=np.column_stack([d['warm_y'],np.maximum(prefix,0)//16])
    for t in range(int(q.max()+1)):
        k=valid[:,t]
        choose=finder.predict(base,act[k,t:t+20],out[k,t:t+20],d['memory'][k])[0].argmax(1)
        assert np.array_equal(actions[k,t],choose)
    net=lambda tag:{k[len(tag):]:v for k,v in d.items() if k.startswith(tag)}
    belief,policy=net('belief_'),net('policy_')
    for k in range(len(REGIMES)):
        cnt=d['history'][k,ok]
        mix=d['shuffled'][k,ok]
        y=d['bits'][k,ok]
        assert min(cnt.min(),mix.min())>=0
        for cols in ([0,1,2,3],[2,3],[1,3]):
            assert np.array_equal(cnt[:,:,cols].sum(2),mix[:,:,cols].sum(2))
        assert np.all(cnt.sum(2)==SAMPLES)
        actual=evaluate(belief,policy,cnt,y)
        for key,v in actual.items():
            assert np.array_equal(v,d[key][k])
        for z in (np.zeros_like(y),1-y,np.ones_like(y)):
            changed=evaluate(belief,policy,cnt,z)
            for key in ('prior','action','values'):
                assert np.array_equal(actual[key],changed[key])
        for cost,choice in enumerate(actual['action']):
            for port in (0,1,2):
                use=choice==port
                if port==0:
                    expect=actual['prior'][use]
                else:
                    expect=actual['cf'][port-1,y[use,port-1],np.flatnonzero(use)]
                assert np.allclose(actual['after'][cost,use],expect,atol=1.e-14,rtol=0)
    return f'{seed} ok'

if __name__=='__main__':
    for row in COHORT:
        print(audit(row),flush=True)
