"""Cross-check neural scoring, cluster admission, short-task law and archives."""
from pathlib import Path
import sys,hashlib
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run54 import ROOT,B53,COHORT,read,package,make_summary,admission,examples,c,a,digest
from matched53 import match,objective
from score54 import short_value,NOVEL,generate,TEST,prior,true_gain,learn
from heldout54 import DEST,MAIN


def archives(root,prefix,seeds):
    fit = (root/'audit/fit.log').read_text()
    assert fit.replace(' fit ',' replay ')==(root/'audit/replay.log').read_text()
    logged = {int(line.split()[0]):line.split() for line in fit.splitlines()}
    assert len(fit.splitlines())==len(seeds) and set(logged)==set(seeds)
    total = 0
    for seed,fields in logged.items():
        path = root/f'artifacts/{prefix}_{seed}.zip'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==fields[-1]
        _,d = read(path)
        assert len(d)==int(fields[3]) and all(np.isfinite(v).all() for v in d.values())
        total += len(d)
    print(prefix,len(seeds),'archives',total,'arrays')


def check(seed,lines,tapes):
    meta,d = read(ROOT/f'artifacts/goal_{seed}.zip')
    start,base,(tr,va) = package(seed)
    assert meta['base']==base and meta['bits']==32 and meta['blocks']==[98304,49152]
    assert np.array_equal(start,d['start'])
    for k,data in [('train',tr),('valid',va)]:
        assert np.array_equal(digest(*data[1:]),d[k+'_hash'])
    summary,feedback = make_summary(tr)
    payout,episodes,unknown = admission(tr,va,summary)
    assert unknown==meta['unknown']
    l53 = objective(tr[0],match(*tr[:3]))
    l53v = objective(va[0],match(*va[:3]))
    close = lambda x,y:np.testing.assert_allclose(x,y,rtol=0,atol=2e-13)
    close(l53(start),lines.loc[seed,'A_loss'])
    for m in a.PREFIX:
        where = d['examples'][:,0]==m
        assert where.sum()==1024
        np.testing.assert_array_equal(np.sort(d['labels'][where,0]),np.sort(d['labels'][where,2]))
        assert not np.array_equal(d['labels'][where,0],d['labels'][where,2])
    for i in [0,57,1023,1024,1801,2047]:
        route = d['examples'][i]
        close(summary(*route)[0],d['features'][i])
        close(feedback(*route),d['labels'][i,:2])
    # Compute conditional returns from disjoint m-1 decisions by direct removal.
    tasks,idx,hits,_,ep = va
    for pos,m in enumerate(a.PREFIX):
        j = hits[:,pos]
        success = j/m
        change = tasks.change(m-1)
        w = (change[idx,np.maximum(0,j-1)]*success+
             change[idx,np.minimum(j,m-1)]*(1-success))
        ref = (tasks.change(m-1) @ a.kernel(m,m-1).T)[idx,j]
        close(w,ref)
        close((tasks.change(1) @ a.kernel(m,1).T)[idx,j],
              tasks.change(1)[idx,0]*(1-success)+tasks.change(1)[idx,1]*success)
    for arm in c.ARMS:
        proposal,final = d[arm+'_proposal'],d[arm+'_final']
        before,after = [episodes(t,arm=='short') for t in (start,proposal)]
        delta = after-before
        se = delta.std(ddof=1)/np.sqrt(len(delta))
        use = delta.mean()>3*se
        close(d[arm+'_evidence'],[before.mean(),after.mean(),delta.mean(),se,use])
        assert np.array_equal(final,proposal if use else start)
        assert np.array_equal(proposal,d[arm+'_trail'][-1])
        assert np.all(np.diff(d[arm+'_scores'].max(1))>=-1e-12)
        close(l53(final),lines.loc[seed,arm+'_loss'])
        close(l53v(final),lines.loc[seed,arm+'_valid_loss'])
        if arm!='old':
            prefix = arm+'_model_'
            model = {k[len(prefix):]:v for k,v in d.items() if k.startswith(prefix)}
            assert np.array_equal(model['init'],d['full_model_init'])
            x = np.array([summary(m,*r)[0] for m,r in zip(a.PREFIX,c.shapes(proposal))])
            close(c.utility(model,x).mean(),d[arm+'_scores'][-1].max())
        else:
            close(-l53(proposal),d[arm+'_scores'][-1].max())
    nets,g,act,_,_ = prior(seed)
    gt = true_gain(seed)
    for n in NOVEL:
        tape = digest(*generate(seed,544,n,TEST)).tobytes().hex()
        frame = tapes[(tapes.seed==seed)&(tapes.n==n)]
        assert set(frame.tape)=={tape} and len(frame)==21 and (frame.ready==1).all()
        # Integrate the one-bit and payoff joint probability using beta moments.
        exact,change = short_value(n,nets,g,gt,act)
        mu = (np.arange(n+1)+1)/(n+2)
        second = mu*(np.arange(n+1)+2)/(n+3)
        p0 = g0 = gt[0]
        s = gt[1]-g0
        alt = change[:,:,0]*(p0*(1-mu)+s*(mu-second))+change[:,:,1]*(p0*mu+s*second)
        close(exact,learn.H*alt)
    print(seed,'OK')


if __name__=='__main__':
    seeds = [int(r['seed']) for r in COHORT]
    lines = pd.read_csv(ROOT/'results/lines.csv',index_col='seed')
    test = pd.read_csv(ROOT/'results/test.csv.gz')
    assert not test.duplicated(['seed','n','price','method']).any()
    assert test.blocks.between(0,2).all() and len(test)==24*6*3*7
    archives(ROOT,'goal',seeds)
    for seed in seeds:
        check(seed,lines,test)
    if 'main' not in sys.argv:
        archives(DEST,'transfer',MAIN)
    print('OK')
