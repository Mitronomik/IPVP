"""Independent NumPy forward, budget and decision audit, with optional exact retraining."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import depth as d


def sigmoid(z):
    return 1/(1+np.exp(-z))


def check_one(a, row, r):
    seed=int(row['seed'])
    mode=row["mode"]
    def arr(name):
        return a[mode+'_'+name]
    def check(key,value):
        np.testing.assert_allclose(value,float(row[key]),atol=2e-8,rtol=0,err_msg=key)

    x,y=arr("x"),arr("y")
    i=d.MODES.index(mode)
    xr,yr=d.draw(d.rng(seed,11+i),mode,1024)
    np.testing.assert_array_equal(xr,x)
    np.testing.assert_array_equal(yr,y)
    assert x.shape==(1024,11) and y.shape==(1024,)
    # Rebuild network predictions from raw snapshots with no PyTorch calls.
    x=x.astype(np.float64)
    h=np.zeros((len(x),4,8))
    out=[]
    cell=a["core.cell.weight"]
    for j in range(4):
        msg=np.zeros_like(h)
        msg[:,:-1]=h[:,1:]*x[:,8:,None]
        h=np.tanh(np.dstack((x[:,4:8,None]/3,msg)) @ cell.T)
        if j!=2:
            out.append(sigmoid(h[:,0]@a["core.head.weight"].ravel()))
    p=arr('p').astype(np.float64)
    np.testing.assert_allclose(np.column_stack(out),p,atol=2e-6,rtol=0)
    feature=np.column_stack((abs(x[:,:8])/7,abs(out[0]-.5)*2))
    def layer(j,z):
        key='gate.model.'+str(j)
        return z@a[key+'.weight'].T+a[key+'.bias']
    raw=layer(2,np.tanh(layer(0,feature)))
    np.testing.assert_allclose(raw,arr('gain'),rtol=0,atol=2e-6)
    K=np.array([1,2,4])
    def plan(cost):
        return (np.column_stack((np.zeros(len(y)),arr('gain')))-cost*K).argmax(1)
    ids=plan(.01)
    np.testing.assert_array_equal(ids,arr('pick'))
    ix=np.arange(len(y))
    np.testing.assert_allclose(p[ix,ids],arr('actual'),rtol=0,atol=2e-6)
    check('avg_depth',K[ids].mean())
    check('cheap',K[plan(.002)].mean())
    check('expensive',K[plan(.05)].mean())
    check('depth_before',K[ids[:512]].mean())
    check('depth_after',K[ids[512:]].mean())
    for j,k in enumerate(K):
        check('share'+str(k),(ids==j).mean())
    err=(p-y[:,None])**2
    reward=.25-err-K*.01
    check('brier',err[ix,ids].mean())
    check('net',reward[ix,ids].mean())
    fixed,lo,hi=a['calibration']
    check('fixed',reward[:,int(fixed)].mean())
    check('fixed_passes',K[int(fixed)])
    check('lo',lo)
    check('hi',hi)
    u=abs(p[:,0]-.5)
    simple=(u<lo).astype(int)+(u<hi).astype(int)
    np.testing.assert_array_equal(simple,arr('simple'))
    check('confidence',reward[ix,simple].mean())
    rank=arr('rank')
    order=np.argsort(np.abs(arr('p')[:,0]-.5),kind='stable')
    np.testing.assert_array_equal(rank[order],np.sort(ids)[::-1])
    check('matched',reward[ix,rank].mean())
    lottery=np.stack([r.permutation(ids) for _ in range(128)])
    np.testing.assert_array_equal(np.sort(lottery,axis=1),np.tile(np.sort(ids),(128,1)))
    check('lottery',reward[ix,lottery].mean())
    for j,k in enumerate(K):
        check('always'+str(k), reward[:,j].mean())
    diff=float(row['net'])
    passed=sum(np.mean(ids==j)>=.1 for j in range(3))>=2 and (
        K[plan(.002)].mean()-K[plan(.05)].mean()>=.25 and
        diff-max(float(row['lottery']),float(row['fixed']))>=.003 and
        diff>max(float(row['matched']),float(row['confidence'])))
    assert int(row['pass'])==int(passed)


def verify(path, retrain):
    d.setup()
    with (path/'scores.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==52
    expected=[(seed,mode) for seed in d.SEEDS for mode in d.MODES]
    assert [(int(v['seed']),v['mode']) for v in rows]==expected
    for seed in d.SEEDS:
        with np.load(path/f'line{seed}.npz',allow_pickle=False) as a:
            assert a['p_loss'].shape==(600,) and a['g_loss'].shape==(800,)
            assert np.all(a['g_counts'].sum(1)==128)
            assert all(np.isfinite(a[k]).all() for k in a)
            for i,mode in enumerate(d.MODES):
                row=next(v for v in rows if int(v['seed'])==seed and v['mode']==mode)
                check_one(a,row,np.random.default_rng(np.random.SeedSequence([seed,21+i])))
            if retrain:
                records,copy=d.simulate(seed)
                assert set(a)==set(copy)
                for k,v in copy.items():
                    np.testing.assert_array_equal(a[k],v,strict=True)
                for rec in records:
                    row=next(v for v in rows if int(v['seed'])==seed and v['mode']==rec['mode'])
                    assert row=={k:str(v) for k,v in rec.items()}
    report=json.loads((path/'summary.json').read_text())
    assert report==d.summarize(rows)
    def lb(mode,key):
        x=np.array([float(v['net'])-float(v[key]) for v in rows if v['mode']==mode])
        return x.mean()-2.178813*np.std(x,ddof=1)/np.sqrt(13)
    def above(mode):
        return min(lb(mode,k) for k in ('fixed','lottery','confidence','matched'))>0
    m=sum(int(v['pass']) for v in rows if v['mode']=='base')
    primary=m>=10 and above('base')
    assert report['decision']['primary']==primary
    assert report['decision']['transfer']==(primary and above('new'))
    print('13 seeds, 4 regimes, 53 248 decisions, 159 744 predictions verified')
    print('128 exact-budget assignments per seed and regime verified')
    print('primary lines',m,report['decision'])
    if retrain:
        print('13 independent retrainings equal all recorded arrays and scores')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('results',type=Path)
    args.add_argument('--retrain',action='store_true')
    if not __debug__:
        raise RuntimeError('Run without -O')
    opt=args.parse_args()
    verify(opt.results,opt.retrain)
