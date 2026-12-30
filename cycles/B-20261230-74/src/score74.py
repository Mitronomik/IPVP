"""Measure future answers after choices are locked. Never feed their outcomes back."""
import pandas as pd
from train74 import (sys,np,ROOT,STORE,PRICE,REVIEW,HOLD,RUNS,LAWS,T,SIZE,CAP,sub,
                     read,seal,filehash,record)
from decide74 import M,PRIMARY,SCENES,POLICIES,bank,environment_target,probes
from decide74 import CASES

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
            rng = np.random.default_rng([7405,line,j])
            coin = rng.integers(2,size=(M,T,SIZE),dtype='i1')
            uniform = rng.random((M,T,SIZE))
            record(raw,f'{line}_{law}',dict(active=y,code=c,coin=coin,uniform=uniform))
            meta[path.stem] = filehash(path)
    seal('outcomes',raw,meta,mode)
    return raw


def evaluate(raw):
    rows,timing = [],[]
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
                    z = out['world'][tok].astype(bool)
                    y = np.where(z[:,None,None],regular,iid)
                    hit = truth['code'][idx,y,answer]>0
                    for r,(scene,policy) in enumerate(CASES):
                        s = out['signal'][SCENES.index(scene),tok].astype(bool)
                        check = d['plan'][r,tok]>=2
                        buy = d['buy'][r,tok]
                        change = (k in STALLED)&buy
                        ask = (d['seen'][r,tok]>=0).sum(1)
                        give = d['give'][r,tok]
                        spend = REVIEW*buy+ask+check
                        assert spend.max()<=CAP
                        net = (give*(4*hit.sum(2)-3*SIZE)).sum(1)-PRICE*spend
                        fp,tp,fn = s&~z,s&z,~s&z
                        for half in (1,2):
                            mask = (np.arange(M)//32+1)==half
                            def count(v):
                                return v[mask].sum()
                            rows.append(dict(line=line,run=k,law=law,token=tok,scene=scene,policy=policy,half=half,
                                episodes=mask.sum(),checks=count(check),reviews=count(buy),changes=count(change),
                                probes=count(ask),spend=count(spend),maximum=spend[mask].max(),
                                claims=count(give)*SIZE,errors=count(give[:,:,None]&~hit),
                                fp=count(fp),blocked=count(fp&check&~buy),tp=count(tp),kept=count(tp&change),
                                fn=count(fn),found=count(fn&check&change),unneeded=count(change&~z),
                                useful=count(change&z),net=count(net)))
                        if policy=='agent':
                            for b in range(8):
                                v = slice(8*b,8*b+8)
                                timing.append(dict(run=k,scene=scene,block=b+1,episodes=8,
                                    checks=check[v].sum(),buys=buy[v].sum(),net=net[v].sum()))
    result = pd.DataFrame(timing).groupby(['run','scene','block'],as_index=False).sum()
    result.to_csv(OUT/'timing.csv',index=False)
    return pd.DataFrame(rows)


def aggregate(df,keys):
    op = {k:'sum' for k in df.loc[:,'episodes':'net']}
    op['maximum'] = 'max'
    x = df.groupby(keys,as_index=False).agg(op)
    for k in ('checks','reviews','changes','spend','net'):
        x['avg_'+k] = x[k]/x.episodes
    for v,n in [('blocked','fp'),('kept','tp'),('found','fn')]:
        x['avg_'+v] = x[v]/x[n].replace(0,np.nan)
    x['utility'] = x.net/(SIZE*T*x.episodes)
    return x


def criteria(d):
    rows = []
    for (k,law),part in d.groupby(['run','law']):
        subdf = part[part.scene.isin(PRIMARY)]
        u = aggregate(subdf,['scene','policy']).set_index(['scene','policy'])
        late = aggregate(subdf[subdf.half==2],['scene','policy']).set_index(['scene','policy'])
        good,bad = [late.loc[(a,'agent')] for a in PRIMARY]
        extra = bad.avg_checks-good.avg_checks-(late.loc[('random','blank'),'avg_checks']
                                                -late.loc[('reliable','blank'),'avg_checks'])
        mean = u.utility.groupby('policy').mean()
        random = u.loc['random'].utility
        adapt = bad.avg_checks>=.7 and good.avg_checks<=.25 and extra>=.30
        action = bad.avg_blocked>=.7 and bad.avg_kept>=.8 and bad.avg_found>=.7
        gain = (random.agent>max(random.trust,random.coin) and
                mean.agent>max(mean.trust,mean.always,mean.blank))
        agents = u.xs('agent',level='policy')
        worst = (agents.utility-u.xs('never',level='policy').utility).min()
        safe = agents.avg_reviews.max()<=.15 and worst>=-.02
        stalled = k in STALLED
        passed = adapt and action and gain if stalled else safe
        rows.append(dict(run=k,law=law,reliable=good.avg_checks,random=bad.avg_checks,extra=extra,
            blocked=bad.avg_blocked,kept=bad.avg_kept,found=bad.avg_found,
            random_vs_trust=random.agent-random.trust,random_vs_coin=random.agent-random.coin,
            utility=mean.agent,vs_trust=mean.agent-mean.trust,vs_always=mean.agent-mean.always,
            vs_blank=mean.agent-mean.blank,vs_rule=mean.agent-mean.rule,vs_direct=mean.agent-mean.direct,
            reviews_max=agents.avg_reviews.max(),worst=worst,maximum=part.maximum.max(),
            adapt=adapt if stalled else None,action=action if stalled else None,
            gain=gain if stalled else None,safe=safe if not stalled else None,
            passed=passed and part.maximum.max()<=CAP))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'criteria.csv',index=False)
    print(df.round(5).to_string(index=False))


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    df = evaluate(outcomes(mode))
    df.to_csv(OUT/'lines.csv',index=False)
    df['cohort'] = np.where(df.run.isin(STALLED),'stalled','active')
    for name,keys in [('runs',['run','law','scene','policy','half']),
                      ('halves',['cohort','scene','policy','half']),
                      ('pooled',['cohort','scene','policy'])]:
        aggregate(df,keys).to_csv(OUT/(name+'.csv'),index=False)
    primary = df[df.scene.isin(PRIMARY)]
    aggregate(primary,['cohort','policy']).to_csv(OUT/'mixture.csv',index=False)
    p = aggregate(primary,['run','law','line','policy'])
    p.pivot(index=['run','law','line'],columns='policy',values='utility').to_csv(OUT/'paired.csv')
    criteria(df)
