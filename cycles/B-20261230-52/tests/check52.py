"""Independent cash, leakage, adoption, spending and archive tests for B52 and B52A."""
from pathlib import Path
import sys,hashlib
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run52 import (ROOT,COHORT,KNOWN,NOVEL,VALID,TEST,ai,learn,read,generate,issue,
                   feedback,parent,unpack,digest)
from only52 import A,stream,effects
from score52 import decisions,PRICE,H,true_gain,rewards


def records(root,prefix,arrays):
    log = (root/'audit/fit.log').read_text()
    assert log.replace(' fit ',' replay ')==(root/'audit/replay.log').read_text()
    assert len(log.splitlines())==24
    for line,row in zip(log.splitlines(),COHORT,strict=True):
        seed = int(row['seed'])
        file = root/f'artifacts/{prefix}_{seed}.zip'
        assert line.split()[0]==row['seed']
        assert line.split()[-1]==hashlib.sha256(file.read_bytes()).hexdigest()
        h,d = read(file)
        assert h['row']==row and len(d)==arrays and all(np.isfinite(v).all() for v in d.values())
        yield seed,h,d


def urn(n,nets,g,gt):
    # Independent sequential recursion for number of hits in purchased block.
    k = np.arange(n+1)[:,None]
    law = np.ones_like(k,dtype=float)
    for i in range(ai.M):
        p = (1+k+np.arange(i+1))/(n+i+2)
        law = np.pad(law*p,((0,0),(1,0)))+np.pad(law*(1-p),((0,0),(0,1)))
    np.testing.assert_allclose(law.sum(1),1.,atol=1e-12)
    def cash(t,m):
        f = ai.forecast(nets[0],t,np.full_like(t,m))
        action = f>-g[0]/(g[1]-g[0])
        mu = (t+1)/(m+2)
        return action*H*((1-mu)*gt[0]+mu*gt[1])
    check = (cash(k+np.arange(ai.M+1),n+ai.M)*law).sum(1)-cash(k,n).ravel()-PRICE
    np.testing.assert_allclose(check,rewards(n,nets,g,gt)[2],rtol=0,atol=2e-12)


def check_feedback(seed,nets,g,actions):
    n = 16
    ids,k,ans,fut = generate(seed,521,n,VALID)
    for x,y in zip((ids,k,ans),stream(seed,521,n,VALID),strict=True):
        np.testing.assert_array_equal(x,y)
    _,m = issue(n,nets,g,actions,ids,k,PRICE)
    def access(mask):
        assert np.array_equal(mask,m)
        return ans[mask],fut[mask]
    gross = feedback(n,nets,g,actions,ids,k,m,access)
    other = feedback(n,nets,g,actions,ids,k,m,lambda ix:(
        np.where(m,ans,ai.M-ans)[ix],np.where(m,fut,H-fut)[ix]))
    np.testing.assert_array_equal(gross,other)
    # Independently enumerate all leave-one-out splits. No payoff tape passed to effects.
    loo,reuse = effects(n,nets,g,actions,ids,k,m,lambda ix:ans[ix])
    old,new = actions[:,ids[m]]
    cases = np.arange(min(128,len(loo)))
    bits = (np.arange(ai.M)[None,:]<ans[m][cases,None]).astype(int)
    now = k[m][cases,None]
    def decision(t,b):
        old1,new1 = old[cases,None],new[cases,None]
        back = ai.rollback(nets[0],g,old1,new1,t,np.full_like(t,b))
        return np.where(back,old1,new1)
    first = decision(now,n)
    leave = decision(now+bits.sum(1,keepdims=True)-bits,n+ai.M-1)
    allbits = decision(now+bits.sum(1,keepdims=True),n+ai.M)
    for x,y in [(loo,leave),(reuse,allbits)]:
        np.testing.assert_allclose(x[cases],((y-first)*H*g[bits]).mean(1),rtol=0,atol=1e-12)
    np.testing.assert_allclose(gross[cases],(allbits-first).ravel()*
                               (gtot(g,fut[m][cases])),atol=1e-12,rtol=0)


def gtot(g,f):
    return (H-f)*g[0]+f*g[1]


def main():
    a,b = [pd.read_csv(folder/'results/tapes.csv') for folder in (ROOT,A)]
    pd.testing.assert_frame_equal(a.drop(columns='decisions'),b.drop(columns='decisions'))
    assert len(a)==24*25 and not a.duplicated(['seed','n','price']).any()
    for folder in (ROOT,A):
        frame = pd.read_csv(folder/'results/outcomes.csv.gz')
        assert (frame.gain<=frame.ceiling+1e-10).all() and (frame.ceiling<=frame.free+1e-10).all()
        assert (frame.blocks<=2).all() and (frame.blocks>=0).all()
        np.testing.assert_allclose(frame.gain,frame.kept-frame.wasted,atol=1e-12,rtol=0)
        np.testing.assert_allclose(frame.blocks*frame.price,frame.cost,atol=1e-12,rtol=0)
        pair = frame.pivot(index=['seed','n','price'],columns='policy',values='blocks')
        np.testing.assert_allclose(pair.learned,pair.random)
    for first,second in zip(records(ROOT,'spending',27),records(A,'only',34),strict=True):
        seed,h,d = first
        alt,ha,da = second
        nets,g,actions,sha = parent(seed)
        assert seed==alt and h['base']==ha['base']==sha
        assert np.array_equal(d['records'],da['records'])
        gt = true_gain(seed)
        check_feedback(seed,nets,g,actions)
        da.update(cutoffs=d['cutoffs'],simple_scores=d['simple_scores'])
        for n in (*KNOWN,*NOVEL,0):
            urn(n,nets,g,gt)
        for n in (6,56):
            ids,k,ans,fut = generate(seed,524,n,TEST)
            for x in (d,da):
                prev = np.ones_like(ids,bool)
                for price in (.008,.016,.032):
                    m = decisions(x,n,nets,g,actions,ids,k,price)
                    assert not (m['learned']&~prev).any()
                    assert not (m['learned']&~m['parent']).any()
                    prev = m['learned']
                    if price==PRICE:
                        original,_ = ai.purchase(nets,g,*actions[:,ids],k,np.full_like(k,n),np.full_like(k,H))
                        np.testing.assert_array_equal(m['parent'],original)
            ref = a[(a.seed==seed)&(a.n==n)]
            assert set(ref.sha)=={digest(ids,k,ans,fut).tobytes().hex()}
        for x in (d,da):
            for key,v in x.items():
                if key.endswith(('_validation','_control')):
                    assert v[-1]==int(v[0]>3*v[1] and v[2]>3*v[3])
        print(seed,'OK archives, paired logs, visible outcomes, costs, selection, held-out bits, exact laws')
    print('OK 48 archives, 1464 arrays, 24 parents, 600 matched test cells')


if __name__=='__main__':
    main()
