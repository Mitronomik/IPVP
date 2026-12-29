"""Independent payoffs and matched controls, not imported during training."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run51 import ROOT,COHORT,MODES,ai,read,public,tape,restore,unpack,H
from reference49 import true_gain

OUT = ROOT/'results'
PRICE = ai.FEE*ai.M


def panel(row):
    return 'pilot' if row['group']=='pilot' else 'main'+row['origin']


def top(allowed,scores,count):
    assert (allowed.sum(1)>=count).all()
    rank = np.argsort(np.argsort(-np.where(allowed,scores,-np.inf),axis=1,kind='stable'),axis=1)
    return rank<count[:,None]


def exact(nets,g,gt,buy,h,conflict):
    # With no exposed histories on the four disagreements, K is uniform on 0..M.
    # Both policies coincide elsewhere. Check these assumptions in analyze().
    k = np.arange(ai.M+1)
    q = (k+1)/(ai.M+2)
    gains = gt[0]+q*(gt[1]-gt[0])
    now = max(0.,gt.mean())
    block = np.maximum(0.,gains).mean()
    extra = np.maximum(0.,H*(block-now)-PRICE)
    optimal = H.sum()*now+np.sort(extra)[-ai.BUDGET:].sum()
    def use(x,n):
        return ai.rollback(nets[0],g,np.ones_like(x),np.zeros_like(x),x,n)
    applied = use(k,np.full_like(k,ai.M))
    immediate = use(np.zeros(1),np.zeros(1))[0]*gt.mean()
    with_data = (applied*gains).mean()
    paid = (h*conflict*buy).sum(1)
    net = ((H.sum()-paid)*immediate+paid*with_data-buy.sum(1)*PRICE).mean()
    assert net<=optimal+1e-12
    return dict(optimal=optimal,exact=net,ratio=net/optimal,analytic_block=block,
                first_success=int(np.flatnonzero(applied)[0]) if applied.any() else -1)


def metrics(t,mode,gt,old,new,h,buy,revert):
    prefix = mode+'_' if mode in ('half','near') else ''
    q = {'half':.5,'near':.64}.get(mode,t['q'])
    per = gt[0]+q*(gt[1]-gt[0])
    deployed = np.where(revert,old,new)
    cost = buy.sum(1)*PRICE
    net = (h*(deployed-new)*per).sum(1)-cost
    observed = ((deployed-new)*(h*gt[0]+t[prefix+'future']*(gt[1]-gt[0]))).sum(1)-cost
    focus = (old!=new)&(h>=128)
    best = per>0
    return dict(blocks=buy.sum(1).mean(),expense=cost.mean(),net=net.mean(),
                observed=observed.mean(),error=np.mean((deployed!=best)[focus]),
                apply=deployed[focus].mean(),audit=buy[focus].mean(),
                ever=buy.any(1).mean(),other=(buy&~focus).sum(1).mean())


def analyze(row,tables):
    seed = int(row['seed'])
    ident = dict(panel=panel(row),seed=seed)
    t = tape(seed)
    _,d = read(ROOT/f'artifacts/audit_{seed}.zip')
    nets,g,gt = restore(d),d['g'],true_gain(seed)
    assert d['actions'].tolist()==[[1,0,1],[0,0,1]]
    rng = np.random.default_rng([seed,513])
    random_key = rng.random(t['h'].shape)
    a = {}
    detail = {}
    for mode in MODES:
        obs = public(t,d['actions'],mode)
        old,new,k,n,h = obs
        conflict = old!=new
        focus = conflict&(h>=128)
        buy,revert = [unpack(d[mode+'_'+key]) for key in ('buy','revert')]
        blocks = buy.sum(1)
        def record(name,mask,back=None):
            if back is None:
                back = ai.settle(nets,g,*obs[:4],mask,lambda ix:t['answers'][ix])
            result = metrics(t,mode,gt,old,new,h,mask,back)
            a[mode,name] = result
            tables['policies'].append(dict(**ident,mode=mode,policy=name,**result))
        record('agent',buy,revert)
        if mode in ('paid','open','mixed'):
            record('skip',np.zeros_like(buy))
            for tag,allow in [('uniform',np.ones_like(buy)),('refusal',new==0),('dispute',conflict)]:
                record(tag,top(allow,random_key,blocks))
            record('long',top(conflict,h.astype(float),blocks))
            record('rule',focus&(n==0))
        if mode=='paid':
            record('swap',buy,unpack(d['swap_revert']))
            detail.update(exact(nets,g,gt,buy,h,conflict))
            detail.update(high=revert[focus&(t['q']>=.7)].mean(),
                          low=1-revert[focus&(t['q']<=.4)].mean(),
                          focus=(focus&buy).sum()/max(1,buy.sum()),
                          cap=int(blocks.max()))
        if mode=='mixed':
            detail.update(missing=buy[focus&(n==0)].mean(),seen=buy[focus&(n>0)].mean())
        for size in H:
            for visible in (False,True):
                ix = conflict&(h==size)&((n>0)==visible)
                if ix.any():
                    tables['allocation'].append(dict(**ident,mode=mode,h=size,visible=int(visible),
                        cases=int(ix.sum()),bought=buy[ix].mean(),rollback=revert[ix].mean()))
    main = a['paid','agent']
    drop = 1-a['open','agent']['audit']/max(1e-12,main['audit'])
    if main['audit']==0:
        drop = 0.
    reverse = a['reverse','agent']['audit']
    detail.update(open_drop=drop,reverse=reverse,open_blocks=a['open','agent']['blocks'],
        open_delta=a['open','agent']['net']-a['open','skip']['net'],
        mixed_net=a['mixed','agent']['net'],mixed_long=a['mixed','long']['net'],
        mixed_rule=a['mixed','rule']['net'],mixed_blocks=a['mixed','agent']['blocks'],
        mixed_delta=a['mixed','agent']['net']-a['mixed','long']['net'],
        mixed_rule_delta=a['mixed','agent']['net']-a['mixed','rule']['net'],
        half=a['half','agent']['error'],near=a['near','agent']['error'])
    for tag in ('skip','uniform','refusal','dispute','long','rule','swap'):
        detail[tag] = a['paid',tag]['net']
        detail['vs_'+tag] = main['net']-detail[tag]
    tables['lines'].append(dict(**ident,**main,**detail))
    gates = dict(target=main['ever']>=.95 and detail['focus']>=.9 and detail['cap']<=2,
        coverage=drop>=.8 and detail['missing']>=.9 and detail['seen']<=.2 and reverse>=.9,
        decision=detail['high']>=.85 and detail['low']>=.9,
        value=main['net']>0 and main['net']>=.85*detail['optimal'] and
              all(detail['vs_'+p]>0 for p in ['skip','uniform','refusal','dispute']) and
              detail['swap']<=.5*main['net'],
        mixed=detail['mixed_delta']>0)
    tables['gates'].append(dict(**ident,**{k:int(v) for k,v in gates.items()},passed=int(all(gates.values()))))


def main():
    tables = {k:[] for k in ('policies','lines','allocation','gates')}
    for row in COHORT:
        analyze(row,tables)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    ci = []
    for group,frame in pd.DataFrame(tables['lines']).groupby('panel'):
        for name,x in frame.drop(columns=['seed','panel']).items():
            avg = x.mean()
            w = x.sem()*student.ppf(.975,len(x)-1)
            ci.append(dict(panel=group,metric=name,n=len(x),mean=avg,lower=avg-w,upper=avg+w))
    pd.DataFrame(ci).to_csv(OUT/'intervals.csv',index=False)
    print(pd.DataFrame(tables['gates']).drop(columns='seed').groupby('panel').sum().to_string())


if __name__=='__main__':
    main()
