"""Frozen paired, stratified trajectory bootstrap. No per-window resampling."""
import json
import numpy as np
from acquire import TOL, rng

SERIES = (4100001,4200001,4300001)
LIVES = 12
BLOCK = 4
KINDS = ('single','pair','absent','noise')


def read(folder):
    blocks = []
    for s in SERIES:
        for i in range(0,LIVES,BLOCK):
            with np.load(folder/f'{s}_{i:02d}.npz',allow_pickle=False) as data:
                blocks.append(dict(data))
    return {k:np.concatenate([z[k] for z in blocks]) for k in blocks[0]}


def choices(z):
    a, sh, u = np.moveaxis(z['choice'],-1,0)
    return dict(A=a, U=u, R=np.zeros_like(a), J=np.ones_like(a), S=np.full_like(a,2),
                shuffled=sh, frequency=z['frequency'], oracle=z['mse'].argmin(-1))


def take(v,idx):
    return np.take_along_axis(v,idx[...,None],-1)[...,0]


def aggregate(z):
    n = len(SERIES)*LIVES
    ix = rng(SERIES[0],821).integers(LIVES,size=(20000,len(SERIES),LIVES))
    ix = (ix+LIVES*np.arange(len(SERIES))[None,:,None]).reshape(20000,n)
    kind = z['kind']
    pair = kind==1
    assert kind.shape == (n,3,72)
    assert np.all([np.all((kind==i).sum(-1)==cnt) for i,cnt in enumerate((24,24,12,12))])
    assert len(np.unique(z['seeds'])) == n*8
    for v in z.values():
        if v.dtype.kind=='f':
            assert np.isfinite(v).all()
    def report(diff):
        means = diff.reshape(len(SERIES),LIVES).mean(1)
        ci = np.percentile(diff[ix].mean(1),[2.5,97.5])
        return dict(mean=float(diff.mean()),ci95=ci.tolist(),by_series=means.tolist(),
                    wins=int((means>0).sum()),sd=float(diff.std(ddof=1)),
                    mde_approx=float(diff.std(ddof=1)*2.8/np.sqrt(n)))
    info = (np.ptp(z['pool_feedback'],axis=-1)>TOL).sum(axis=(1,3))
    req = z['pool_request']
    sel = np.take_along_axis(z['pool_delta'][:,:,None,:],req,axis=3)
    train = dict(visible_per_life=480, requests_per_life_per_arm=120,
                 informative_A_U=info.sum(0).tolist(),
                 informative_gain=report(info[:,0]-info[:,1]),
                 score_positive=int((z['pool_delta']>TOL).sum()),
                 score_positive_selected_A_U=(sel>TOL).sum(axis=(0,1,3)).tolist(),
                 overlap=sum(len(np.intersect1d(a,u)) for a,u in req.reshape(-1,2,30)),
                 cached_searches=int(z['pool_distinct'].sum()),
                 cached_cost=int(z['pool_actual'].sum()),
                 full_cost=int(z['pool_costs'].sum()))
    train['selected_only_U_cost']=int(np.take_along_axis(
        z['pool_actual'],req[:,:,1],axis=2).sum())
    train['selected_only_U_searches']=int(np.take_along_axis(
        z['pool_distinct'],req[:,:,1],axis=2).sum())
    same = []
    for i in range(n):
        def pairs(x):
            return [tuple(sorted(a.split('+'))) for a in x.ravel() if '+' in a]
        seen = set(pairs(z['joint_laws'][i])+pairs(z['pool_laws'][i]))
        same.append(sum(k in seen for k in pairs(z['laws'][i])))
    out = dict(training=train,exam_pairs_seen_in_training=sum(same))
    policies, err = {}, {}
    menus = np.sort(z['ids'],axis=-1)
    different = (menus!=menus[...,0:1,:]).any(-1)
    base = z['mse'][...,0]
    opportunity = base-z['mse'].min(-1)>TOL
    for name,idx in choices(z).items():
        mse = take(z['mse'],idx)
        cost = take(z['cost'],idx)
        diff = base-mse
        err[name] = mse[pair].reshape(n,-1).mean(1)
        policies[name] = dict(
            mse={k:float(mse[kind==i].mean()) for i,k in enumerate(KINDS)},
            pair_series=err[name].reshape(-1,LIVES).mean(1).tolist(),
            pair_routes=np.bincount(idx[pair],minlength=3).tolist(),
            changed=int(take(different,idx)[pair].sum()),
            improvements=int((diff[pair]>TOL).sum()),
            harms=int((diff[pair]<-TOL).sum()),
            missed=int((opportunity & (diff<=TOL) & pair).sum()),
            strict=int(take(z['strict'],idx)[pair].sum()),
            both=int(take(z['both'],idx)[pair].sum()),
            mean_cost=float(cost.mean()))
    out['policies']=policies
    gains = {}
    for name in ('R','U','shuffled','frequency'):
        g = report(err[name]-err['A'])
        g['relative']=float(g['mean']/err[name].mean())
        gains[name]=g
    out['gains']=gains
    a, r = policies['A'],policies['R']
    tests={}
    for name in ('R','U'):
        g = gains[name]
        tests['primary_'+name]=bool(g['relative']>=.05 and g['ci95'][0]>0 and g['wins']>=2)
    tests['more_informative']=train['informative_gain']['ci95'][0]>0
    for name in ('shuffled','frequency'):
        tests['beat_'+name]=gains[name]['ci95'][0]>0
    tests['menu_change']=bool(a['changed']>=.05*pair.sum())
    tests['error_change']=a['improvements']+a['harms']>=30
    tests['strict']=a['strict']>=r['strict']
    for k in ('single','absent','noise'):
        tests[k]=a['mse'][k]<=1.05*r['mse'][k]
    tests['cost']=a['mean_cost']<=1.05*r['mean_cost']
    out.update(criteria=tests,passed=all(tests.values()))
    return out


def summarize(folder, verify):
    path = folder/'summary.json'
    body = json.dumps(aggregate(read(folder)),indent=2,allow_nan=False)+'\n'
    if verify:
        assert path.read_text()==body
    else:
        with path.open('x') as f:
            f.write(body)
    print('summary.json verified' if verify else 'summary.json saved')
