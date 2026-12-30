"""Audit H16-S from archived inputs and ledgers. No imports from the experiment.

For ablations, remove hidden inputs and direct terms physically, solve the
centered ridge problem by SVD, then restore zeros in the archived coordinates.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats

EQ = np.testing.assert_array_equal
REFERENCE = {
    'train.npz':'11cfa7440190d887fbefcec672870b7f1017a14b26fe7fb723512cd196e356f0',
    'models.npz':'9f24d323ec6d35b14b3763b89848722e4b4f9a119eb8079d794473a22493e0c1'
}


def near(a,b,key):
    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-10,equal_nan=False,err_msg=key)


def read(path):
    if path.name in REFERENCE:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==REFERENCE[path.name]
    with np.load(path,allow_pickle=False) as archive:
        data = dict(archive)
        assert len(data)==len(archive.files) and all(np.isfinite(v).all() for v in data.values())
    return data


def refit(d,models,controls):
    EQ(d['seeds'][:96],[(s,k,s+1000) for s in (163001,163002) for k in range(48)])
    loss = (.8*d['current'][:96]+.2*d['old'][:96]+5.e-10*d['mac'][:96]).mean(axis=-1)
    first,obs,trial = d['x'][:96],d['obs'][:96],d['probe'][:96,:,0]
    assert set(controls)=={f'{name}_{s}_{key}' for name in ('parent','hidden')
                           for s in (2,3) for key in ('w','b')}
    fitted,worst = {},0.
    for stage in (2,3):
        prefix = first if stage==2 else np.concatenate([first,obs],axis=-1)
        p = prefix.shape[-1]
        x = np.concatenate([prefix,trial],axis=-1).reshape(-1,p+7)
        y = (loss[:,:,stage,0]-loss[:,:,stage,1]).reshape(-1,1)
        mu,sd = x.mean(axis=0),x.std(axis=0).clip(min=1.e-9)
        hidden = np.random.default_rng(165000+stage).standard_normal((p+7,48))*(1/np.sqrt(p+7))
        for key,value in [('center',mu),('scale',sd),('hidden',hidden)]:
            near(models[f'{stage}_{key}'],value,key)
        for option,tail in [('full',range(7)),('parent',[0,1,4]),('hidden',[])]:
            keep = np.array([*range(p),*(p+k for k in tail)])
            terms = np.r_[keep,np.arange(p+7,p+7+48)]
            z = (x[:,keep]-mu[keep])/sd[keep]
            a = np.column_stack([z,np.tanh(z @ hidden[keep])])
            u,s,vh = np.linalg.svd(a-a.mean(axis=0),full_matrices=False)
            w = vh.T @ ((s/(s*s+8))[:,None]*(u.T @ (y-y.mean(axis=0))))
            b = y.mean(axis=0)-a.mean(axis=0) @ w
            padded = np.zeros((p+7+48,1))
            padded[terms] = w
            archive,key = (models,str(stage)) if option=='full' else (controls,f'{option}_{stage}')
            for field,value in [('w',padded),('b',b)]:
                stored = archive[f'{key}_{field}']
                assert value.shape==stored.shape
                near(value,stored,f'{key}_{field}')
                worst = max(worst,float(np.max(np.abs(value-stored))))
            excluded = np.setdiff1d(np.arange(p+7),keep)
            near(archive[key+'_w'][excluded],0.,'excluded coordinates')
            fitted[stage,option] = keep,w,b
    print('H16 training and models verified. 6 SVD readouts, max absolute error',worst)
    return fitted


def validate(d):
    schema = dict(x=(14,),obs=(3,),trial=(7,),gate=(3,),selected=(2,),scores=(4,),
                  ledger=(2,2,6,4),snapshots=(332,),deployed=(332,))
    assert set(d)==set(schema)|{'seeds'}
    EQ(d['seeds'],[(s,i,s+1000) for s in range(166101,166105) for i in range(64)])
    assert d['seeds'].dtype.kind in 'iu'
    for k,dims in schema.items():
        assert d[k].shape==(256,8,*dims),k
        assert d[k].dtype.kind in 'iu' if k=='selected' else d[k].dtype==np.float64,k
    x = d['x']
    assert np.isin(x[...,0],[3,6,9,12]).all() and (x>=0).all()
    assert (x[...,:2]==x[:,:1,:2]).all()
    for i,j in [(4,5),(1,6),(2,7)]:
        EQ(x[:,i],x[:,j])
        EQ(d['selected'][:,i,0],d['selected'][:,j,0])
        EQ(d['gate'][:,i,:2],d['gate'][:,j,:2])
    assert (d['obs']>=0).all()
    t = d['trial']
    EQ(t[...,1]-t[...,2],t[...,3])
    EQ(t[...,4]-t[...,5],t[...,6])
    assert (t[...,[0,1,2,4,5]]>=0).all()


def replay(d,models,fitted):
    def predict(k,x,option=None):
        def m(name):
            return models[f'{k}_{name}']
        z = (x-m('center'))/m('scale')
        if option:
            keep,w,b = fitted[k,option]
        else:
            keep,w,b = slice(None),m('w'),m('b')
        z = z[...,keep]
        f = np.concatenate([z,np.tanh(z @ m('hidden')[keep])],axis=-1)
        return f @ w+b

    x = d['x']
    first_scores = predict(7,x)
    start = np.concatenate([np.zeros((256,8,1)),first_scores],axis=-1).argmax(-1)
    observe = start==1
    EQ(d['obs'][~observe],0.)
    follow = np.zeros((256,8))
    after_a = np.concatenate([x,d['obs']],axis=-1)
    follow[observe] = predict(5,after_a[observe])[:,0]
    near(np.dstack([first_scores,follow]),d['gate'],'gate')
    order = (start==2)|(observe&(follow>0))
    EQ(np.stack([start,order],axis=-1),d['selected'])
    for k in ('trial','scores','ledger','snapshots','deployed'):
        EQ(d[k][~order],0.)
    scores = np.zeros((256,8,4))
    for stage,prefix in [(2,x),(3,after_a)]:
        mask = order&(observe==(stage==3))
        terminal = np.column_stack([prefix[mask],d['trial'][mask]])
        raw = [predict(stage,terminal,name) for name in ('full','parent','hidden')]
        raw.append(predict(stage-2,prefix[mask]))
        scores[mask] = np.column_stack(raw)
    near(scores,d['scores'],'terminal predictions')
    EQ(scores>0,d['scores']>0)
    for i,j in [(4,5),(1,6),(2,7)]:
        match = order[:,i]&order[:,j]
        EQ(d['snapshots'][match,i],d['snapshots'][match,j])
    print('2048 initial queries, follow-up gates and all masked final decisions verified')
    return order,observe,(scores>0).astype(int)


def account(d,order,observe,acts):
    n = d['x'][order,0].astype(int)
    u,v = n*(n+6),(n+3)*(n+9)
    paid_a = (240*u+24000)*observe[order]
    paid_t = 1600*u+1360*v
    paid = np.column_stack([paid_a,paid_a+paid_t])
    unit = np.column_stack([1200*u,1200*v])[:,None,:,None]
    now = np.arange(6)==0
    overhead = paid[:,:,None,None]*now
    budget = (7200*v)[:,None,None,None]
    steps = (budget-overhead)//unit
    charged = overhead+unit*steps+20000*now
    assert (steps>0).all() and (charged<=3400000).all()
    current,old,mac,updates = np.moveaxis(d['ledger'][order],-1,0)
    assert (current>=0).all() and (old>=0).all()
    EQ(charged,mac)
    EQ(steps,updates)
    for k,width in [('snapshots',n),('deployed',n+3*acts[order,0])]:
        state = d[k][order]
        size = width*(width+7)+2
        EQ(state[np.arange(332)>=size[:,None]],0.)
        assert np.any(state!=0.,axis=1).all()
    losses = (.8*current+.2*old+5.e-10*mac).mean(axis=-1)
    selected = np.zeros(acts.shape)
    selected[order] = losses[np.arange(len(n))[:,None],[1,1,1,0],acts[order]]
    print('All trial, observation and continuation budgets verified for',len(n),'trials')
    return selected


def recompute(order,observe,acts,loss):
    contrasts = {}
    for idx,label in enumerate(('parent','hidden','stop'),1):
        gap = loss[...,idx]-loss[...,0]
        EQ(gap[~order],0.)
        different = acts[...,0]!=acts[...,idx]
        if idx<3:
            EQ(gap[~different],0.)
        per_line = gap.sum(axis=1)/8
        m = per_line.mean()
        if per_line.std(ddof=1):
            test = stats.ttest_1samp(per_line,0.)
            lo,hi = test.confidence_interval(.95)
            p = test.pvalue
        else:
            lo,hi,p = m,m,float(m==0)
        series = [part.mean() for part in np.split(per_line,4)]
        contrasts[label] = dict(mean=m,low=lo,high=hi,p=p,adjusted=p,series=series,
                                changed=int(different[order].sum()),
                                wins=int((gap>0).sum()),losses=int((gap<0).sum()))
    # With two hypotheses, the Holm adjustment is max(p_i, 2 * p_min), capped at one.
    bound = 2*min(contrasts[k]['p'] for k in ('parent','hidden'))
    for key,c in contrasts.items():
        if key!='stop':
            c['adjusted'] = min(1.,max(c['p'],bound))
        c['passed'] = bool(c['low']>0 and c['adjusted']<=.05 and
                           np.count_nonzero(np.array(c['series'])>0)>=3)
    n,lines = int(order.sum()),int(order.any(axis=1).sum())
    coverage = n>=48 and lines>=24 and contrasts['parent']['changed']>=8
    primary = coverage and all(contrasts[k]['passed'] for k in ('parent','hidden'))
    return dict(n=n,lines=lines,after_A=int(observe[order].sum()),growth=acts[order].sum(axis=0).tolist(),
                contrasts=contrasts,coverage=coverage,primary=primary,
                practical=primary and contrasts['stop']['passed'])


def compare(expected,found,key='summary'):
    if isinstance(expected,dict):
        assert isinstance(found,dict) and expected.keys()==found.keys(),key
        return sum(compare(v,found[k],key+'.'+k) for k,v in expected.items())
    if isinstance(expected,list):
        assert isinstance(found,list) and len(expected)==len(found),key
        return sum(compare(v,found[i],key+'.'+str(i)) for i,v in enumerate(expected))
    if type(expected) in (bool,int):
        assert type(found) is type(expected) and found==expected,key
    else:
        assert type(found) is float,key
        near(expected,found,key)
    return 1


def audit(root,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    root,out = Path(root),Path(out)
    models = read(root/'models.npz')
    fitted = refit(read(root/'train.npz'),models,read(out/'controls.npz'))
    d = read(out/'records.npz')
    validate(d)
    order,observe,acts = replay(d,models,fitted)
    loss = account(d,order,observe,acts)
    expected = recompute(order,observe,acts,loss)
    values = compare(expected,json.loads((out/'summary.json').read_text()))
    print('All',values,'summary values verified including paired tests, Holm, coverage and verdicts')
    print('primary',expected['primary'],'practical',expected['practical'],'PASS audit')
    return True


if __name__=='__main__':
    audit(*sys.argv[1:])
