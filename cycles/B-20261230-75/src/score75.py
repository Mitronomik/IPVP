"""Measure future answers after choices are locked. Never feed their outcomes back."""
import pandas as pd
from train75 import (sys,np,ROOT,STORE,PRICE,REVIEW,HOLD,RUNS,LAWS,T,SIZE,CAP,sub,
                     read,seal,filehash,record)
from decide75 import M,SCENES,POLICIES,bank,environment_target,probes
from decide75 import CASES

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
            rng = np.random.default_rng([7505,line,j])
            coin = rng.integers(2,size=(M,T,SIZE),dtype='i1')
            uniform = rng.random((M,T,SIZE))
            record(raw,f'{line}_{law}',dict(active=y,code=c,coin=coin,uniform=uniform))
            meta[path.stem] = filehash(path)
    seal('outcomes',raw,meta,mode)
    return raw


PRIMARY = ('stable','drop32')
EDGE = dict(zip(SCENES,[32,32,20,44,20]))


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
                        blocked = fp&check&~buy
                        b = EDGE[scene]
                        quiet = (~check & (buy==s))[b-4:b].all()
                        times = np.flatnonzero(check[b:])+1
                        wait = int(times[0]) if quiet and times.size else 0
                        rows.append(dict(line=line,run=k,law=law,token=tok,scene=scene,policy=policy,
                            seq=1,episodes=M,checks=check.sum(),reviews=buy.sum(),changes=change.sum(),
                            probes=ask.sum(),spend=spend.sum(),maximum=spend.max(),
                            claims=give.sum()*SIZE,errors=(give[:,:,None]&~hit).sum(),
                            fp=fp.sum(),blocked=blocked.sum(),tp=tp.sum(),kept=(tp&change).sum(),
                            fn=fn.sum(),found=(fn&check&change).sum(),unneeded=(change&~z).sum(),
                            useful=(change&z).sum(),quiet=int(quiet),resume6=int(0<wait<=6),
                            resume12=int(0<wait<=12),resume=int(wait>0),wait=wait,
                            first6=check[b:b+6].sum(),after16=check[b:b+16].sum(),
                            late_checks=check[48:].sum(),late_fp=fp[48:].sum(),late_blocked=blocked[48:].sum(),
                            post_checks=check[32:].sum(),post_spend=spend[32:].sum(),post_net=net[32:].sum(),net=net.sum()))
                        if policy in ('agent','old','fixed','sham'):
                            for a in range(0,M,4):
                                v = slice(a,a+4)
                                timing.append(dict(run=k,scene=scene,policy=policy,start=a+1,episodes=4,
                                    checks=check[v].sum(),buys=buy[v].sum(),spend=spend[v].sum(),net=net[v].sum()))
    result = pd.DataFrame(timing).groupby(['run','scene','policy','start'],as_index=False).sum()
    result.to_csv(OUT/'timing.csv',index=False)
    return pd.DataFrame(rows)


def aggregate(df,keys):
    op = {k:'sum' for k in df.loc[:,'seq':'net']}
    op['maximum'] = 'max'
    x = df.groupby(keys,as_index=False).agg(op)
    for k in ('checks','reviews','changes','spend'):
        x['avg_'+k] = x[k]/x.episodes
    for v,n in [('blocked','fp'),('late_blocked','late_fp'),('quiet','seq'),
                ('resume6','quiet'),('resume12','quiet'),('resume','quiet'),('wait','resume')]:
        x['avg_'+v] = x[v]/x[n].replace(0,np.nan)
    for k,n in [('post_checks',32),('post_spend',32),('late_checks',16),('first6',6),('after16',16)]:
        x['avg_'+k] = x[k]/(n*x.seq)
    x['utility'] = x.net/(SIZE*T*x.episodes)
    x['post_u'] = x.post_net/(SIZE*T*32*x.seq)
    return x


def criteria(d):
    rows = []
    for (k,law),part in d.groupby(['run','law']):
        subdf = part[part.scene.isin(PRIMARY)]
        u = aggregate(subdf,['scene','policy']).set_index(['scene','policy'])
        good,bad = [u.loc[(a,'agent')] for a in PRIMARY]
        delta = bad.avg_late_checks-good.avg_late_checks
        effect = bad.avg_late_checks-u.loc[('drop32','sham'),'avg_late_checks']
        mean = u.utility.groupby('policy').mean()
        spend = u.avg_spend.groupby('policy').mean()
        post = u.loc['drop32'].post_u
        stable = good.utility-u.loc[('stable','old'),'utility']
        resume = good.avg_post_checks<=.3 and bad.avg_quiet>=.25 and bad.avg_resume12>=.6
        adapt = delta>=.3 and effect>=.2 and bad.avg_late_blocked>=.6
        gain = (post.agent>max(post.old,post.trust) and mean.agent>max(mean.old,mean.fixed) and stable>=-.01)
        agents = u.xs('agent',level='policy')
        worst = (agents.utility-u.xs('never',level='policy').utility).min()
        safe = agents.avg_reviews.max()<=.15 and worst>=-.02
        stalled = k in STALLED
        passed = resume and adapt and gain if stalled else safe
        rows.append(dict(run=k,law=law,stable_rate=good.avg_post_checks,quiet=bad.quiet,resumed=bad.resume12,
            resumed_rate=bad.avg_resume12,delta=delta,effect=effect,blocked=bad.avg_late_blocked,
            post_old=post.agent-post.old,post_trust=post.agent-post.trust,stable_old=stable,
            utility=mean.agent,vs_old=mean.agent-mean.old,vs_fixed=mean.agent-mean.fixed,
            reviews_max=agents.avg_reviews.max(),worst=worst,maximum=part.maximum.max(),
            extra=spend.agent-spend.old,no_extra=spend.agent<=spend.old,
            resume=resume if stalled else None,adapt=adapt if stalled else None,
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
    for name,keys in [('runs',['run','law','scene','policy']),('pooled',['cohort','scene','policy'])]:
        aggregate(df,keys).to_csv(OUT/(name+'.csv'),index=False)
    primary = df[df.scene.isin(PRIMARY)]
    aggregate(primary,['cohort','policy']).to_csv(OUT/'mixture.csv',index=False)
    p = aggregate(primary,['run','law','line','policy'])
    p.pivot(index=['run','law','line'],columns='policy',values='utility').to_csv(OUT/'paired.csv')
    criteria(df)
