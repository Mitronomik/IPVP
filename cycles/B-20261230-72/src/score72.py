"""Measure future answers after choices are locked. Never feed their outcomes back."""
import pandas as pd
from train72 import (sys,np,ROOT,STORE,PRICE,REVIEW,HOLD,RUNS,LAWS,T,SIZE,CAP,sub,
                     read,seal,filehash,record)
from decide72 import M,PRIMARY,SCENES,POLICIES,CASES,bank,environment_target,probes

OUT = ROOT/'results'
STALLED = (661,663,664)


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
            rng = np.random.default_rng([7205,line,j])
            coin = rng.integers(2,size=(M,T,SIZE),dtype='i1')
            uniform = rng.random((M,T,SIZE))
            record(raw,f'{line}_{law}',dict(active=y,code=c,coin=coin,uniform=uniform))
            meta[path.stem] = filehash(path)
    seal('outcomes',raw,meta,mode)
    return raw


def evaluate(raw):
    rows,timing = [],[]
    clock = np.arange(T)
    for line in HOLD:
        for law in LAWS:
            _,out = read(STORE/f'choices_{line}_{law}.zip')
            truth = sub(raw,f'{line}_{law}')
            for k in RUNS:
                d = sub(out,str(k))
                assert (d['future']>=1024).all()
                idx = d['future']-1024
                answer = d['a'][d['future']]
                for tok in (0,1):
                    regular = np.where(out['state'][tok,:,:,None],truth['active'][idx],truth['coin'])
                    iid = answer^(truth['uniform']>=d['rate'][tok])
                    for r,(scene,policy) in enumerate(CASES):
                        y = np.where(clock[None,:,None]>=SCENES[scene][0],regular,iid)
                        hit = truth['code'][idx,y,answer]>0
                        when = d['when'][r,tok]
                        ask = d['seen'][r,tok]>=0
                        give = d['give'][r,tok]
                        paid = when>=0
                        q = ask.sum(1)
                        after = clock>=when[:,None]
                        spend = REVIEW*paid+q
                        assert spend.max()<=CAP
                        net = (give*(4*hit.sum(2)-3*SIZE)).sum(1)-PRICE*spend
                        onset = SCENES[scene][0]
                        v = d['values'][list(SCENES).index(scene),tok,:,0,:2].astype(float)
                        rows.append(dict(line=line,run=k,law=law,token=tok,scene=scene,policy=policy,
                            episodes=M,reviews=paid.sum(),
                            ontime=((when>=onset)&(when<onset+2)).sum(),before=(paid&(when<onset)).sum(),
                            pred_now=v[:,0].sum() if policy=='agent' else np.nan,
                            pred_wait=v[:,1].sum() if policy=='agent' else np.nan,early=(paid&(when<2)).sum(),
                            premature=(paid&(when<4)).sum(),timely=((when>=4)&(when<6)).sum(),
                            follow=(paid&(ask&after).any(1)).sum(),only_probe=((~paid)&(q>0)).sum(),
                            same_round=(ask&(clock==when[:,None])).sum(),direct=(give&~ask).sum()*SIZE,
                            claims=give.sum()*SIZE,errors=(give[:,:,None]&~hit).sum(),
                            probes=q.sum(),spend=spend.sum(),maximum=spend.max(),net=net.sum()))
                        if policy=='agent':
                            for t in range(T):
                                timing.append(dict(run=k,scene=scene,round=t+1,episodes=M,
                                    buys=(when==t).sum(),probes=ask[:,t].sum(),issue=give[:,t].sum()))
    result = pd.DataFrame(timing).groupby(['run','scene','round'],as_index=False).sum()
    result.to_csv(OUT/'timing.csv',index=False)
    return pd.DataFrame(rows)


def aggregate(df,keys):
    op = {k:'sum' for k in df.loc[:,'episodes':'net']}
    op['maximum'] = 'max'
    x = df.groupby(keys,as_index=False).agg(op)
    for key in ('reviews','early','premature','timely','follow','probes','spend'):
        x['avg_'+key] = x[key]/x.episodes
    x.loc[x.policy!='agent',['pred_now','pred_wait']] = np.nan
    for key in ('ontime','before','pred_now','pred_wait'):
        x['avg_'+key] = x[key]/x.episodes
    n = SIZE*T*x.episodes
    x['accuracy'] = 1-x.errors/x.claims.replace(0,np.nan)
    x['coverage'] = x.claims/n
    x['utility'] = x.net/n
    return x


def criteria(runs):
    rows = []
    for (k,law),part in runs.groupby(['run','law']):
        p = part[part.scene.isin(PRIMARY)]
        u = p.groupby('policy').utility.mean()
        t = p.set_index(['scene','policy'])
        e,l,z = [t.loc[(s,'agent')] for s in PRIMARY]
        mask = t.loc[('late','mask')]
        def contrast(s):
            a = t.loc[(s,'agent')]
            return (a.avg_pred_wait-a.avg_pred_now,
                    (t.loc[(s,'skip'),'utility']-t.loc[(s,'first'),'utility'])*T*SIZE)
        ep,er = contrast('early')
        lp,lr = contrast('late')
        pre = mask.avg_premature-l.avg_premature
        lift = l.utility-mask.utility
        late_gain = l.utility-t.loc[('late','prior'),'utility']
        early_gain = e.utility-t.loc[('early','first'),'utility']
        active_gain = e.utility-t.loc[('early','never'),'utility']
        timing = (e.avg_early>=.8 and l.avg_premature<=.15 and l.avg_timely>=.7
                  and z.avg_reviews<=.15 and min(e.avg_follow,l.avg_follow)>=.7)
        signs = ep<0 and er<0 and lp>0 and lr>0
        effect = pre>=.10 and lift>0
        value = (min(e.utility,l.utility)>0 and early_gain>=-.02 and late_gain>=.05 and
                 z.utility>=-.015 and u.agent>max(u.prior,u.never,u['first'],u.fifth))
        safe = e.avg_reviews<=.15 and active_gain>=-.02
        passed = timing and signs and effect and value if k in STALLED else safe
        rows.append(dict(run=k,law=law,early=e.avg_early,premature=l.avg_premature,timely=l.avg_timely,
                  unwarranted=z.avg_reviews,follow_e=e.avg_follow,follow_l=l.avg_follow,
                  early_total=e.avg_reviews,active_gain=active_gain,early_gain=early_gain,
                  late_gain=late_gain,null_u=z.utility,mix=u.agent,vs_prior=u.agent-u.prior,
                  vs_first=u.agent-u['first'],vs_fifth=u.agent-u.fifth,vs_never=u.agent-u.never,
                  vs_cut=u.agent-u.cut,early_pred=ep,early_real=er,late_pred=lp,late_real=lr,
                  avoided=pre,vs_mask_late=lift,maximum=part.maximum.max(),
                  timing=timing if k in STALLED else None,signs=signs if k in STALLED else None,
                  effect=effect if k in STALLED else None,value=value if k in STALLED else None,
                  safe=safe if k not in STALLED else None,passed=passed and part.maximum.max()<=CAP))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'criteria.csv',index=False)
    print(df.round(5).to_string(index=False))


def compare(df):
    d = df[df.scene.isin(PRIMARY)]
    g = d.groupby(['run','law','line','scene','policy'])
    v = g.net.sum()/g.episodes.sum()/(T*SIZE)
    p = v.unstack()
    p['skip_minus_first'] = (p.skip-p['first'])*SIZE*T
    for name in ('mask','prior','cut','first','fifth'):
        p['vs_'+name] = p.agent-p[name]
    p.to_csv(OUT/'paired.csv')


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    df = evaluate(outcomes(mode))
    df.to_csv(OUT/'lines.csv',index=False)
    df['cohort'] = np.where(df.run.isin(STALLED),'stalled','active')
    runs = aggregate(df,['run','law','scene','policy'])
    runs.to_csv(OUT/'runs.csv',index=False)
    pooled = aggregate(df,['cohort','scene','policy'])
    pooled.to_csv(OUT/'pooled.csv',index=False)
    compare(df)
    criteria(runs)
