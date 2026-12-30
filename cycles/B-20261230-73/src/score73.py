"""Measure future answers after choices are locked. Never feed their outcomes back."""
import pandas as pd
from train73 import (sys,np,ROOT,STORE,PRICE,REVIEW,HOLD,RUNS,LAWS,T,SIZE,CAP,sub,
                     read,seal,filehash,record)
from decide73 import M,PRIMARY,SCENES,POLICIES,bank,environment_target,probes
from layout73 import CASES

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
            rng = np.random.default_rng([7305,line,j])
            coin = rng.integers(2,size=(M,T,SIZE),dtype='i1')
            uniform = rng.random((M,T,SIZE))
            record(raw,f'{line}_{law}',dict(active=y,code=c,coin=coin,uniform=uniform))
            meta[path.stem] = filehash(path)
    seal('outcomes',raw,meta,mode)
    return raw


def evaluate(raw):
    rows = []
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
                    for r,(h,scene,policy) in enumerate(CASES):
                        onset,archive = SCENES[h,scene]
                        y = np.where(np.arange(T)[None,:,None]>=onset,regular,iid)
                        hit = (truth['code'][idx,y,answer]>0)[:,:h]
                        when = d['when'][r,tok]
                        ask = d['seen'][r,tok,:,:h]>=0
                        give = d['give'][r,tok,:,:h]
                        paid = when>=0
                        spend = REVIEW*paid+ask.sum(1)
                        assert spend.max()<=CAP
                        net = (give*(4*hit.sum(2)-3*SIZE)).sum(1)-PRICE*spend
                        last = when==h-1
                        changed = (k in STALLED)&(when>=archive)
                        success = changed&last&ask[:,-1]
                        paired = np.zeros(M,bool)
                        if scene=='final':
                            other = CASES.index((h,'none',policy))
                            paired = success&(d['when'][other,tok]<0)
                        rows.append(dict(line=line,run=k,law=law,token=tok,horizon=h,scene=scene,policy=policy,
                            episodes=M,reviews=paid.sum(),changed=changed.sum(),before=(paid&(when<onset)).sum(),
                            timely=((when>=onset)&(when<onset+2)).sum(),last=last.sum(),
                            success=success.sum(),paired=paired.sum(),probes=ask.sum(),
                            claims=give.sum()*SIZE,errors=(give[:,:,None]&~hit).sum(),
                            spend=spend.sum(),maximum=spend.max(),net=net.sum()))
    return pd.DataFrame(rows)


def aggregate(df,keys):
    op = {k:'sum' for k in df.loc[:,'episodes':'net']}
    op['maximum'] = 'max'
    x = df.groupby(keys,as_index=False).agg(op)
    for key in ('reviews','changed','before','timely','last','success','paired','probes','spend','net'):
        x['avg_'+key] = x[key]/x.episodes
    n = SIZE*x.horizon*x.episodes
    x['accuracy'] = 1-x.errors/x.claims.replace(0,np.nan)
    x['coverage'] = x.claims/n
    x['utility'] = x.net/n
    return x


def criteria(runs):
    rows = []
    for (k,law,h),part in runs.groupby(['run','law','horizon']):
        t = part.set_index(['scene','policy'])
        n,f,e,m = [t.loc[(s,'agent')] for s in PRIMARY]
        improvement = t.loc[('none','old'),'avg_reviews']-n.avg_reviews
        lift = f.utility-t.loc[('final','old'),'utility']
        forced = t.loc[('final','forced'),'utility']
        zero = t.loc[('final','never'),'utility']
        e_gain = e.utility-t.loc[('early','old'),'utility']
        m_gain = m.utility-t.loc[('middle','old'),'utility']
        worst = min(f.utility-zero,n.utility-t.loc[('none','never'),'utility'])
        quiet = n.avg_reviews<=.15 and improvement>=.30
        take = (f.avg_success>=.70 and f.utility>0 and lift>0 and
                f.utility>=.70*forced and forced>zero and f.avg_paired>=.65)
        keep = e.avg_timely>=.8 and m.avg_timely>=.7 and min(e_gain,m_gain)>=-.02
        safe = max(n.avg_reviews,f.avg_reviews)<=.15 and worst>=-.02
        stalled = k in STALLED
        passed = quiet and take and keep if stalled else safe
        rows.append(dict(run=k,law=law,horizon=h,none=n.avg_reviews,avoided=improvement,
            final=f.avg_reviews,changed_probe=f.avg_success,both=f.avg_paired,utility=f.utility,
            vs_old=lift,forced=forced,never=zero,early=e.avg_timely,middle=m.avg_timely,
            gain_e=e_gain,gain_m=m_gain,worst=worst,maximum=part.maximum.max(),
            quiet=quiet if stalled else None,take=take if stalled else None,
            keep=keep if stalled else None,safe=safe if not stalled else None,
            passed=passed and part.maximum.max()<=CAP))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'criteria.csv',index=False)
    print(df[df.horizon==8].round(5).to_string(index=False))
    print(df.groupby('horizon').passed.sum())


def compare(df):
    g = df[df.scene.isin(PRIMARY)].groupby(['run','law','line','horizon','scene','policy'])
    v = g.net.sum()/g.episodes.sum()
    p = v.unstack()
    for name in ('old','cut','raw','shuffle','forced','never'):
        p['vs_'+name] = p.agent-p[name]
    p.to_csv(OUT/'paired.csv')


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    df = evaluate(outcomes(mode))
    df.to_csv(OUT/'lines.csv',index=False)
    df['cohort'] = np.where(df.run.isin(STALLED),'stalled','active')
    runs = aggregate(df,['run','law','horizon','scene','policy'])
    runs.to_csv(OUT/'runs.csv',index=False)
    pooled = aggregate(df,['cohort','horizon','scene','policy'])
    pooled.to_csv(OUT/'pooled.csv',index=False)
    compare(df)
    criteria(runs)
