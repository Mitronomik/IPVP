"""Audit parents, gradient, withheld logs, selection, restoration and exact cash."""
from pathlib import Path
import sys,hashlib
from math import comb
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run50 import ROOT,B49,ARMS,COHORT,ag,adapt,read,parent,generate,observed,digest
from score50 import DEST,OUT,model,true_gain


def check_gradient(rate):
    rng = np.random.default_rng(59)
    for j in (0,1):
        m = adapt.initialize(rng)
        m['v'] += rng.normal(0,.1,m['v'].shape)
        x = rng.normal(size=(27,2))
        y = rng.integers(2,size=len(x))
        loss,grad = adapt.gradient(m,rate,x,y,j)
        for key in m:
            for index in np.ndindex(m[key].shape):
                v = m[key][index]
                a = []
                for sign in (-1,1):
                    m[key][index] = v+sign*1e-5
                    a.append(adapt.gradient(m,rate,x,y,j)[0])
                m[key][index] = v
                np.testing.assert_allclose((a[1]-a[0])/2e-5,grad[key][index],atol=2e-9,rtol=0)


L = ag.LIMIT
bits = ((np.arange(2**L)[:,None]>>np.arange(L))&1).astype('int8')
j = bits.sum(1)
weights = np.array([1/((L+1)*comb(L,int(i))) for i in j])
posterior = (1+j)/(2+L)


def enumerate_cash(nets,g,gt,trans,code):
    # All strings, independent of the forward recursion used for the report.
    k = np.zeros(len(bits),int)
    active = np.ones(len(bits),bool)
    cash = np.zeros(len(bits))
    for t in range(L+1):
        ix = np.flatnonzero(active)
        if not len(ix):
            break
        x = ag.inputs(k[ix],t,True)
        if not t:
            x[:,0] = 2*code-1
        z = trans(x)
        probe = (ag.forward(nets[1],ag.probe_inputs(z,t,16))[0][:,0]>0)&(t<L)
        use = ag.apply(ag.forecast(nets[0],z),g)&~probe
        cash[ix] += 16*use*(gt[0]+posterior[ix]*(gt[1]-gt[0]))-probe.astype(float)*ag.FEE
        active[ix] = probe
        if t<L:
            k[ix[probe]] += bits[ix[probe],t]
    assert not active.any()
    return weights.dot(cash)


def main():
    empty = pd.read_csv(OUT/'empty.csv.gz')
    old = pd.read_csv(B49/'results/encoding.csv').query("agent=='full'")
    fit = (DEST/'audit/fit.log').read_text()
    assert fit.replace(' fit ',' replay ')==(DEST/'audit/replay.log').read_text()
    assert len(empty)==24*6*101 and len(fit.splitlines())==24
    assert not empty.duplicated(['arm','seed','code']).any()
    for i,(row,line) in enumerate(zip(COHORT,fit.splitlines(),strict=True)):
        seed = int(row['seed'])
        file = DEST/f'artifacts/repair_{seed}.zip'
        nets,g,sha = parent(seed)
        if not i:
            check_gradient(nets[0])
        h,d = read(file)
        if DEST!=ROOT:
            base,original = read(ROOT/f'artifacts/repair_{seed}.zip')
            assert h['lr']==.04 and {k:v for k,v in h.items() if k!='lr'}==base
            for key in original:
                if key.endswith(('_seen','_raw','_rows')) or key=='gain':
                    np.testing.assert_array_equal(original[key],d[key])
        assert h['row']==row and h['base']==sha and len(d)==52
        assert line.split()[0]==row['seed'] and line.split()[-1]==hashlib.sha256(file.read_bytes()).hexdigest()
        assert all(np.isfinite(v).all() for v in d.values())
        gt = true_gain(seed)
        block = empty.loc[empty.seed==seed]
        before = block[block.arm=='original'].iloc[[0,50,100]]
        previous = old[old.seed==seed].sort_values('code')
        np.testing.assert_allclose(before[['pred','use','net16']].values,
                                   previous[['forecast','short','net']].values,atol=1e-12,rtol=0)
        for arm in ARMS:
            for stream in (500,501):
                raw = generate(seed,stream,arm=='signal')
                x,y = observed(*raw,nets[0],g,arm=='selected')
                assert np.array_equal(digest(*raw),d[f'{arm}_{stream}_raw'])
                assert np.array_equal(digest(x,y),d[f'{arm}_{stream}_seen'])
                assert len(y)==d[arm+'_rows'][stream-500]
                if arm=='selected':
                    assert ag.apply(ag.forecast(nets[0],x),g).all()
                    assert np.all(x[x[:,1]==-1,0]==1)
                    assert np.array_equal(d[f'{arm}_{stream}_raw'],d[f'delayed_{stream}_raw'])
            # Independently recompute holdout contrasts for both alternatives.
            best = -1
            top = 0.
            p = ag.forecast(nets[0],x)
            for j in (0,1):
                m = model(d,arm,j)
                f = ag.forecast(nets[0],adapt.encode(m,x,j))
                b = (p-f)*(p+f-2*y)
                pay = np.where(ag.apply(f,g),g[y],0.)-np.where(ag.apply(p,g),g[y],0.)
                err,inc = b.std(ddof=1)/np.sqrt(len(y)),pay.std(ddof=1)/np.sqrt(len(y))
                np.testing.assert_allclose([b.mean(),err,pay.mean(),inc],d[arm+'_stats'][j],atol=1e-12)
                if b.mean()>max(3*err,top) and pay.mean()>3*inc:
                    best,top = j,b.mean()
            assert best==d[arm+'_choice'][0]
            m = model(d,arm,best)
            if arm!='signal':
                for rec in block[block.arm==arm].iloc[[0,50,100]].itertuples():
                    cash = enumerate_cash(nets,g,gt,lambda x:adapt.encode(m,x,best),rec.code)
                    assert abs(cash-rec.net16)<1e-12
        print(seed,'OK replay, support, selection, B49A restoration, 2 x 3 x 4096 strings')
    print('OK gradients, 24 parents, 1248 arrays, 144 candidates, 589824 complete paths')


if __name__=='__main__':
    main()
