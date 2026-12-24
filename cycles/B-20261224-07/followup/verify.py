"""Recompute the counterfactuals in double precision, without importing the network code."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from independent import *
def verify(i):
    seed=7100000+101*i
    with zipfile.ZipFile(f'../artifacts/train_{seed}.zip') as z:
        def weights(prefix,names):
            return {k:read(z,prefix+'/'+k).astype(float) for k in names}
        m=weights('mem/1200','WbUuPp')
        heads=[weights('head/'+k,'AaBb') for k in ('1000','0')]
    check_count=0;worst=0.;gaps=[];changed=0
    with zipfile.ZipFile(f'artifacts/paired_{seed}.zip') as z:
        assert z.testzip() is None
        for c in ('single','strict','complete'):
            g=lambda name:read(z,c+'/'+name)
            signals=g('tape');d=g('place');r=g('rank')
            n=len(d);ii=np.arange(n)
            h=np.zeros((n*4,16))
            for v in signals:h=cell(m,h,v.flatten())
            h=h.reshape(n,4,16)
            for k in range(4):
                history=signals[:,ii,d[:,k]]
                if c=='strict':
                    assert np.all((history//4).sum(0)==4)
                    assert np.all(np.sort((history[:,:,None]%4==np.arange(4)).sum(0),axis=1)==[0,0,4,4])
                if c!='complete' and k in [0,1]:
                    assert np.all((history%2)==(history[0]%2))
                    assert np.all(g('fresh')[:,k]%2!=history[0]%2)
                    assert np.all((history//4)^(history%4//2)==((history[0]//4)^(history[0]%4//2)))
            for key,head in zip(['active','initial'],heads):
                def checked(tag,state,rank):
                    nonlocal check_count,worst,changed
                    q=value(head,state)
                    original=g(key+'/'+('first' if tag=='start' else tag+'_choice')).astype(int)
                    stored=g(key+'/'+tag+'_score')
                    compute=choose(q,rank)-1
                    full=np.column_stack([np.zeros(len(q)),q])
                    j=np.arange(len(q))
                    margin=np.abs(full[j,compute+1]-full[j,original+1])
                    if len(q):
                        gaps.append(margin.max())
                        worst=max(worst,np.abs(stored-q).max())
                    changed+=int((original!=compute).sum())
                    check_count+=len(q)
                    return original
                a=checked('start',h,r[0])
                if c=='complete':continue
                eligible=(a==d[:,0])|(a==d[:,1])
                assert np.array_equal(eligible,g(key+'/eligible'))
                sel=ii[eligible];u=a[sel]
                pos=(u==d[sel,1]).astype(int)
                for tag in ['repeat','fresh']+(['opposite'] if c=='single' else []):
                    obs=signals[7,sel,u] if tag=='repeat' else g(tag)[sel,pos]
                    assert np.array_equal(obs,g(key+'/'+tag+'_reading'))
                    after=h[sel].copy()
                    after[np.arange(len(sel)),u]=cell(m,h[sel,u],obs)
                    checked(tag,after,r[1,sel])
    assert max(gaps)<1.e-5 and worst<1.e-4
    print(i,check_count,'score_error',worst,'different_argmax',changed,'gap',max(gaps))
if __name__=='__main__':
    for i in range(16):verify(i)
