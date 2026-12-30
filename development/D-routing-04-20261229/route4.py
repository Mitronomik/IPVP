"""D-routing-04. Paired sign forecasts and one pre-search choice."""
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
THIRD=Path(os.environ.get('IPVP_ROUTING3',HERE.parent/'D-routing-03-20261229'))
sys.path.insert(0,str(THIRD))
import value03 as v
from agent20 import Ranker

SERIES=(6100001,6200001,6300001)
LIVES,BLOCK=12,4
EPS=1e-10
RATES=(0.,.003,.012)
MODES=('D','V','R','J','S','cheap','shuffled','benefit','safety')
EXPENSE=np.array([14860,14662,0,12288,12288,12288,14860,14662,14662])
KINDS=('single','pair','absent','noise')


def verify_sources():
    v.sources()
    for line in (HERE/'sources.sha256').read_text().splitlines():
        sha,name=line.split('  ')
        assert hashlib.sha256((THIRD/name).read_bytes()).hexdigest()==sha


def changed(menus):
    sorted_ids=np.sort(menus,axis=-1)
    return (sorted_ids[...,1:,:]!=sorted_ids[...,:1,:]).any(axis=-1)


def labels(d,clip=True):
    size=np.abs(d)
    if clip:
        size=np.minimum(size,.1)
    return np.stack([np.maximum(0,size*np.sign(d)),np.maximum(0,-size*np.sign(d)),
                     d>EPS,d< -EPS],axis=-1).astype(float)


def bound(y,valid):
    y=y.copy()
    y[~valid]=0.
    y[:,:2]=np.clip(y[:,:2],0,.1)
    p=y[:,2:]
    p[:]=np.clip(p,0,1)
    p/=np.maximum(1,p.sum(1,keepdims=True))
    return y


class Heads(v.Value):
    def train(self,x,y,menus,perm):
        self.fit_values(x,y,perm)
        f=self.embed(x)
        target=labels(y[:,:1]-y[:,1:])
        valid=changed(menus)
        self.base=(target*valid[...,None]).sum(0)/np.maximum(1,valid.sum(0))[:,None]
        b=target.reshape(len(f),8)
        reg=20*np.eye(f.shape[1])
        reg[0,0]=0
        self.split=np.linalg.solve(f.T@f+reg,f.T@np.column_stack([b,b[perm]]))

    def heads(self,vec,menus,control=False):
        w=self.split[:,8:] if control else self.split[:,:8]
        return bound((self.embed(vec[None])@w).reshape(2,4),changed(menus))


def choose_scores(x):
    return np.r_[0.,x[:,0]-x[:,1]]


def deploy(words,x,y,ranker,model,tariff):
    """Only compute the four magnitude scores used to choose the triple."""
    if x.shape!=(48,4) or y.shape!=(48,2):
        raise ValueError('Expected exactly 48 observed pairs.')
    w=v.Window(words,x,y)
    ids,vec=v.suggestions(w,ranker)
    mag=(model.embed(vec[None])@model.split[:,[0,1,4,5]]).reshape(2,2)
    mag=np.clip(mag,0,.1)*changed(ids)[:,None]
    cost=v.prices(words,ids)
    idx=v.select(choose_scores(mag),cost,tariff)
    g,_,_,actual=w.search(ids[idx].tolist())
    assert actual==cost[idx]
    return idx,g,actual


def assess(seed,book,ranker,model):
    rows,recipe=v.world(seed,book,True)
    cases=[]
    for _,truth,x,y,target in rows:
        w=v.Window(book,x[:48].copy(),y[:48].copy())
        ids,vec=v.suggestions(w,ranker)
        cost=v.prices(book,ids)
        h=model.heads(vec,ids)
        placebo=model.heads(vec,ids,True)
        prior=bound(model.base,changed(ids))
        old=model.gain(vec,ids)
        decision=np.int8([[v.select(choose_scores(h),cost,t),v.select(old,cost,t),
                           0,1,2,cost.argmin(),v.select(choose_scores(placebo),cost,t),
                           v.select(np.r_[0.,h[:,0]],cost,t),v.select(np.r_[0.,-h[:,1]],cost,t)]
                          for t in RATES])
        # Counterfactual evaluator runs only after every allocation is fixed.
        cache={}
        for menu in ids:
            if tuple(menu) not in cache:
                cache[tuple(menu)]=v.panel(w,menu,truth,x[64:],target)
        details=v.stack([cache[tuple(menu)] for menu in ids])
        assert np.array_equal(cost,details['cost'])
        cases.append(dict(ids=ids,heads=h,placebo=placebo,prior=prior,gain=old,
                          decision=decision,**details))
    return dict(**recipe,**v.stack(cases))


def life(s,i):
    seeds=[s+1000*i+j for j in (100,201,202,203,204,301,302,303,304)]
    books=[v.library(k) for k in seeds]
    rows,recipe=v.world(seeds[0],books[0])
    ranker,initial=v.train_joint(seeds[0],books[0],((x[:64],y) for _,_,x,y,_ in rows))
    vec,logs=zip(*(v.train_pool(seeds[j],books[j],ranker) for j in range(1,5)))
    train=v.stack(logs)
    model=Heads(seeds[1])
    perm=(train['perm']+120*np.arange(4)[:,None]).ravel()
    model.train(np.concatenate(vec),np.concatenate(train['feedback']),
                np.concatenate(train['ids']),perm)
    exams=v.stack([assess(seeds[j],books[j],ranker,model) for j in range(5,9)])
    return dict(seeds=seeds,books=np.array(books),joint_weights=ranker.w,
                center=model.center,scale=model.scale,weights=model.weights,
                split=model.split,base=model.base,**initial,
                **{'joint_'+k:x for k,x in recipe.items()},
                **{'pool_'+k:x for k,x in train.items()},**exams)


def restore(z,i):
    ranker=Ranker(int(z['seeds'][i,0]))
    ranker.w=z['joint_weights'][i].copy()
    model=Heads(int(z['seeds'][i,1]))
    for k in ('center','scale','weights','split','base'):
        setattr(model,k,z[k][i].copy())
    return ranker,model


def read(folder):
    blocks=[]
    for s in SERIES:
        for i in range(0,LIVES,BLOCK):
            with np.load(folder/f'{s}_{i:02d}.npz',allow_pickle=False) as z:
                blocks.append(dict(z))
    return {k:np.concatenate([z[k] for z in blocks]) for k in blocks[0]}


def take(a,ids):
    return np.take_along_axis(a,ids[...,None],-1)[...,0]


def aggregate(z):
    n=len(z['seeds'])
    k=z['kind']
    assert len(np.unique(z['seeds']))==9*n
    for v0 in z.values():
        if v0.dtype.kind=='f':
            assert np.isfinite(v0).all()
    assert all(((k==i).sum(-1)==cnt).all() for i,cnt in enumerate((24,24,12,12)))
    assert n%3==0
    m=n//3
    draws=v.rng(SERIES[0],941).integers(m,size=(20000,3,m))
    draws=(draws+np.arange(3)[None,:,None]*m).reshape(-1,n)
    def report(gain):
        paired=gain.reshape(n,-1).mean(1)
        means=paired.reshape(3,m).mean(1)
        return dict(mean=float(paired.mean()),by_series=means.tolist(),
                    wins=int((means>0).sum()),
                    ci95=np.percentile(paired[draws].mean(1),[2.5,97.5]).tolist())
    def passes(rec):
        return bool(rec['ci95'][0]>0 and rec['wins']>=2)
    pair=k==1
    r=z['mse'][...,0]
    d=(r[...,None]-z['mse'][...,1:])[pair]
    target=labels(d,False)
    signals={'D':z['heads'][pair],'prior':z['prior'][pair],
             'shuffled':z['placebo'][pair],'zero':np.zeros_like(target)}
    errors={key:(val-target)**2 for key,val in signals.items()}
    checks={}
    signs={}
    for j,key in enumerate(('benefit','harm')):
        both=np.any(target[:,:,2+j]>0,axis=1)
        delta={b:report((errors[b]-errors['D'])[:,:,2+j]) for b in ('prior','shuffled')}
        checks[key+'_enough']=bool(both.sum()>=30)
        for name,val in delta.items():
            checks[key+'_vs_'+name]=passes(val)
        signs[key]=dict(pairs=int(both.sum()),events=int(target[:,:,2+j].sum()),
                        brier={a:float(y[:,:,2+j].mean()) for a,y in errors.items()},
                        magnitude_mse={a:float(y[:,:,j].mean()) for a,y in errors.items()},
                        gains=delta)
    tied=signals['D'][:,:,2:].mean(-1,keepdims=True)
    split=report((tied-target[:,:,2:])**2-errors['D'][:,:,2:])
    checks['direction']=passes(split)
    tests={}
    panels=[]
    for j,t in enumerate(RATES):
        choices=z['decision'][...,j,:]
        losses,policies={},{}
        for a,name in enumerate(MODES):
            idx=choices[...,a]
            mse=take(z['mse'],idx)
            cost=take(z['cost'],idx)
            net=mse+(cost+EXPENSE[a])*t/1.e6
            losses[name]=net[pair]
            policies[name]=dict(mse={label:float(mse[k==i].mean()) for i,label in enumerate(KINDS)},
                net_pair=float(net[pair].mean()),net_all=float(net.mean()),
                routes=np.bincount(idx[pair],minlength=3).tolist(),
                graph_cost_pair=float(cost[pair].mean()),overhead=int(EXPENSE[a]),
                strict=int(take(z['strict'],idx)[pair].sum()),
                improved=int(((r-mse)[pair]>EPS).sum()),worsened=int(((mse-r)[pair]>EPS).sum()))
        gains={name:report(x-losses['D']) for name,x in losses.items() if name!='D'}
        panels.append(dict(rate=t,policies=policies,gains=gains))
        if j==1:
            for name in ('V','R','S','shuffled','benefit','safety'):
                tests['net_vs_'+name]=passes(gains[name])
            for label in KINDS:
                tests['raw_'+label]=policies['D']['mse'][label]<=1.05*policies['R']['mse'][label]
    return dict(discrimination=all(checks.values()),practical=all(tests.values()),
                passed=all(checks.values()) and all(tests.values()),criteria_sign=checks,
                criteria_policy=tests,signs=signs,direction=split,panels=panels)


def run(folder,verify):
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_sources()
    if not verify:
        folder.mkdir(exist_ok=False)
    for series in SERIES:
        for i in range(0,LIVES,BLOCK):
            path=folder/f'{series}_{i:02d}.npz'
            block=v.stack([life(series,j) for j in range(i,i+BLOCK)])
            if verify:
                with np.load(path,allow_pickle=False) as saved:
                    assert set(block)==set(saved.files)
                    for key,x in block.items():
                        np.testing.assert_array_equal(x,saved[key],strict=True)
            else:
                with path.open('xb') as f:
                    np.savez_compressed(f,**block)
            print(series,i,len(block),'arrays',flush=True)
    summary=aggregate(read(folder))
    path=folder/'summary.json'
    body=json.dumps(summary,indent=2,allow_nan=False)+'\n'
    if verify:
        assert path.read_text()==body
        print('Exact replay matched all arrays and summary.json')
    else:
        with path.open('x') as out:
            out.write(body)
    print(summary['criteria_sign'],summary['criteria_policy'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    run(a.folder,a.verify)
