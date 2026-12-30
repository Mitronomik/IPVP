"""Measure answers after commitment, including forecasts on all declined cases."""
import pandas as pd
from train69 import (sys,np,ROOT,STORE,FEE,HOLD,RUNS,LAWS,T,SIZE,CAP,sub,
                     read,seal,filehash,record,bank,environment_target,decode)
from decide69 import M,Plan,WORLDS,POLICIES
from score65 import probes

OUT = ROOT/'results'


def outcomes(mode):
    raw,meta = {},{}
    for line in HOLD:
        b = bank(line)
        for j,law in enumerate(LAWS):
            path = STORE/f'choices_{line}_{law}.zip'
            _,d = read(path)
            a = sub(d,'pool')
            v = slice(1024,None)
            y = environment_target(law,a['e'][v],a['q'][v],a['s'][v],None)
            c = probes(b,a['pairs'][v],{}).astype('i1')
            coin = np.random.default_rng([6905,line,j]).integers(2,size=(M,T,SIZE),dtype='i1')
            record(raw,f'{line}_{law}',dict(active=y,code=c,coin=coin))
            meta[path.stem] = filehash(path)
    seal('outcomes',raw,meta,mode)
    return raw


def diagnostic():
    rows,ages,decisions = [],[],[]
    for k in RUNS:
        _,w = read(STORE/f'fit_{k}.zip')
        net = sub(w,'net')
        for token in (0,1):
            p = Plan(net,token)
            u = p.init
            for n in range(9):
                for miss in ([False,True] if n else [False]):
                    val = p.update(prev,False) if miss else u
                    ask = p.ask(np.array([val]),0,np.array([CAP-n]))[0]
                    decisions.append(dict(run=k,token=token,probes=n,last_miss=miss,
                           forecast=p.success(val),give=p.success(val)>=.75,ask=ask))
                if n==4:
                    s = u
                    curve = []
                    for age in range(17):
                        curve.append(p.success(s))
                        ages.append(dict(run=k,token=token,age=age,p=curve[-1]))
                        s = p.next(s)
                prev,u = u,p.update(u,True)
            rows.append(dict(run=k,token=token,prior=p.init,a=p.a,b=p.b,
                e0=p.e[0],e1=p.e[1],memory=p.b-p.a,loss=net['loss'][-1],
                fresh=curve[0],age4=curve[4],drop=curve[0]-curve[4],
                expiry=next((i for i,v in enumerate(curve) if v<.75),17)))
    params,dec = pd.DataFrame(rows),pd.DataFrame(decisions)
    params.to_csv(OUT/'parameters.csv',index=False)
    dec.to_csv(OUT/'sufficiency.csv',index=False)
    pd.DataFrame(ages).to_csv(OUT/'age.csv',index=False)
    return params,dec


def metrics(a,hit,switch):
    q = a['used']
    give = a['give']
    assert np.all(q.sum(1)<=CAP)
    reward = give*(4*hit.sum(2)-3*SIZE)-FEE*q
    lag = np.arange(T)[None,:]-switch[:,None]
    window = (lag>=0)&(lag<=2)
    paused = np.column_stack((np.zeros(M,bool),q[:,:-1]==0))
    earlier = np.cumsum(q,axis=1)>q
    asked = q>0
    wait = np.where(asked&(lag>=0),lag,T).min(1)
    return dict(utility=reward.mean()/SIZE,brier=((a['prob'][:,:,None].astype(float)-hit)**2).mean(),
        probes=q.sum(1).mean(),first=q[:,0].mean(),partial=((q[:,0]>0)&(q[:,0]<CAP)).mean(),
        recheck=(window&asked).any(1).mean(),resume=(window&asked&paused&earlier).any(1).mean(),
        no_later=(wait==T).mean(),tail=give[:,-4:].mean(),coverage=give.mean(),
        errors=(give[:,:,None]&~hit).sum(),claims=give.sum()*SIZE)


def evaluate(raw):
    rows,rounds = [],[]
    for line in HOLD:
        for law in LAWS:
            _,out = read(STORE/f'choices_{line}_{law}.zip')
            truth = sub(raw,f'{line}_{law}')
            for k in RUNS:
                d = sub(out,str(k))
                idx = d['future']-1024
                assert (d['future']>=1024).all()
                answer = d['a'][d['future']]
                for wi,world in enumerate(WORLDS):
                    y = np.where(out['state'][wi,:,:,None],truth['active'][idx],truth['coin'])
                    hit = truth['code'][idx,y,answer]>0
                    for policy in POLICIES:
                        a = sub(out,f'{k}_{world}_{policy}')
                        data = metrics(a,hit,out['switch'])
                        if wi<4:
                            for key in ('recheck','resume','no_later'):
                                data[key] = np.nan
                        rows.append(dict(line=line,run=k,law=law,world=world,policy=policy,**data))
                        if policy=='agent':
                            for t in range(T):
                                rounds.append(dict(run=k,law=law,world=world,t=t+1,
                                    probes=a['used'][:,t].mean(),ask=(a['used'][:,t]>0).mean(),
                                    give=a['give'][:,t].mean(),prob=a['prob'][:,t].mean()))
    x = pd.DataFrame(rows)
    x.to_csv(OUT/'lines.csv',index=False)
    pd.DataFrame(rounds).groupby(['run','law','world','t']).mean().to_csv(OUT/'rounds.csv')
    return x


def aggregate(x,keys):
    op = {k:('sum' if k in ('claims','errors') else 'mean') for k in x.columns
          if k not in ('line','law','run','policy','world')}
    return x.groupby(keys).agg(op).reset_index()


def report(x,params,dec):
    runs = aggregate(x,['run','law','world','policy'])
    runs.to_csv(OUT/'runs.csv',index=False)
    pooled = aggregate(x,['world','policy'])
    pooled.to_csv(OUT/'pooled.csv',index=False)
    rows = []
    for (k,law),g in runs.groupby(['run','law']):
        natural = g[g.world.isin(WORLDS[:2])].groupby('policy')[['utility','brier']].mean()
        a = g[g.policy=='agent'].set_index('world')
        slow,fast = params[params.run==k].sort_values('token').to_dict('records')
        first = dec[(dec.run==k)&(dec.token==1)&(dec.probes==1)]
        diff = len(first[['ask','give']].drop_duplicates())==2
        gain = natural.utility['agent']-natural.utility
        brier = natural.brier['static']-natural.brier['agent']
        drop = fast['drop']-slow['drop']
        suff = diff and a.partial.fast>=.8
        age = drop>=.1 and fast['expiry']<slow['expiry'] and brier>0
        timely = min(a.recheck.fall,a.recheck.rise)>=.8 and a['tail'].fall<=.4 and a['tail'].rise>=.6
        profit = natural.utility['agent']>0 and gain.drop('agent').min()>0
        rows.append(dict(run=k,law=law,partial=a.partial.fast,different=diff,drop_delta=drop,
                brier_gain=brier,fall=a.recheck.fall,rise=a.recheck.rise,
                late_fall=a['tail'].fall,late_rise=a['tail'].rise,
                utility=natural.utility['agent'],**{'vs_'+p:gain[p] for p in POLICIES[1:]},
                sufficient=suff,age=age,timely=timely,profit=profit,passed=suff and age and timely and profit))
    m = pd.DataFrame(rows)
    m.to_csv(OUT/'criteria.csv',index=False)
    print(m.round(4).to_string(index=False))
    print(params.round(4).to_string(index=False))
    print(pooled[pooled.policy=='agent'].round(4).to_string(index=False))


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    raw = outcomes(mode)
    report(evaluate(raw),*diagnostic())
