"""Post-freeze external scoring. Confidence comparisons always keep the old claim set."""
import pandas as pd
from train67 import (sys,np,ROOT,STORE,B66,PRICE,HOLD,RUNS,LAWS,VARIANTS,sub,read,
                     filehash,seal,record,bank,environment_target)
from decide67 import GROUPS,KINDS
from score65 import probes

OUT = ROOT/'results'
POLICIES = ('old',*KINDS,'matched')


def outcomes(mode):
    raw,meta = {},{}
    for line in HOLD:
        path = STORE/f'choices_{line}.zip'
        _,d = read(path)
        b = bank(line)
        meta[str(line)] = [filehash(path),b['parent']]
        for law in LAWS:
            a = sub(d,law)
            y = environment_target(law,a['e'],a['q'],a['s'],None)
            assert np.all(y[::2]!=y[1::2])
            c = probes(b,a['pairs'],{})[np.arange(len(y)),y]
            record(raw,f'{law}_{line}',dict(active=y,code=c.astype('i1')))
    seal('outcomes',raw,meta,mode)
    return raw


def validation():
    rows = []
    for k in RUNS:
        _,w = read(STORE/f'fit_{k}.zip')
        for kind in VARIANTS:
            v = sub(w,kind)
            rows.append(dict(run=k,model=kind,train=(w['train__a']!=2).sum(),
                  valid=(w['valid__a']!=2).sum(),gain=v['gain'][0],se=v['gain'][1],
                  selected=bool(v['adopt'][0])))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'selection.csv',index=False)
    return df


def frames(raw):
    _,prev = read(B66/'outcomes.zip')
    _,matched = read(STORE/'matched.zip')
    state = np.arange(4).repeat(512)
    idx = np.arange(len(state))
    for j,line in enumerate(HOLD):
        _,data = read(STORE/f'choices_{line}.zip')
        _,original = read(B66/f'choices_{line}.zip')
        for law in LAWS:
            for group in GROUPS:
                repeat = group=='repeat'
                gaps = (original if repeat else data)[law+'__gaps']
                code = (prev if repeat else raw)[f'{law}_{line}__code']
                possible = (state<3)&~gaps[idx,state%3]
                for k in RUNS:
                    name = f'{law}_{group}_{k}'
                    a = sub(data,name)
                    z = a['a']
                    claim = z!=2
                    hit = claim&(code[idx%512,z%2]>0)
                    assert np.all(claim==(a['p']>=.75))
                    out = dict(line=line,run=k,law=law,group=group,lost=state==3,
                         possible=possible,claim=claim,hit=hit,query=a['route']!=0,p=a['p'])
                    for kind in KINDS:
                        out[kind] = a[kind]
                        out[kind+'_keep'] = a[kind+'_a']!=2
                    out['matched_keep'] = matched[name][j]!=2
                    yield pd.DataFrame(out)


def mean(x):
    return x.mean() if len(x) else np.nan


def measure_group(f):
    claimed,hit,lost,possible,p = [f[t].to_numpy() for t in ('claim','hit','lost','possible','p')]
    blind = claimed&lost
    good = hit&possible
    cost = PRICE*f['query'].mean()
    rows = []
    for kind in POLICIES:
        keep = claimed if kind=='old' else f[kind+'_keep'].to_numpy()
        v = f[kind].to_numpy() if kind in KINDS else p
        assert not np.any(keep&~claimed)
        dropped = claimed&~keep
        rows.append(dict(policy=kind,n=len(f),old_claims=claimed.sum(),
            old_acc=mean(hit[claimed]),pred=mean(v[claimed]),
            brier=mean((v[claimed]-hit[claimed])**2),
            old_lost=blind.sum(),lost_p=mean(v[blind]),lost_acc=mean(hit[blind]),
            gap=abs(mean(v[blind])-mean(hit[blind])),lost_stop=mean(~keep[lost]),
            lost_withdraw=mean(~keep[blind]),lost_remaining=keep[lost].sum(),
            withdrawn=dropped.sum(),withdraw_p=mean(p[dropped]),withdraw_acc=mean(hit[dropped]),
            withdraw_new=mean(v[dropped]),false_stop=(good&dropped).sum(),known=good.sum(),
            retained=mean(keep[good]),answered=keep.sum(),errors=(keep&~hit).sum(),
            coverage=keep.mean(),risk=mean(~hit[keep]),cost=cost,
            utility=(keep*(4*hit-3)).mean()-cost))
    return rows


def report(f,selection):
    tables = {}
    for name,key in [('pooled',['group']),('stages',['group','law']),
                     ('runs',['group','run','law']),('lines',['group','run','law','line'])]:
        rows = []
        for vals,g in f.groupby(key):
            rows.extend(dict(**dict(zip(key,vals)),**d) for d in measure_group(g))
        t = pd.DataFrame(rows)
        t.to_csv(OUT/(name+'.csv'),index=False)
        tables[name] = t
    t = tables['runs']
    t = t[t.group=='fresh'].set_index(['run','law','policy'])
    old,ctx,scalar,sham,matched = [t.xs(k,level='policy') for k in POLICIES]
    np.testing.assert_array_equal(matched.answered,ctx.answered)
    m = ctx.copy()
    m['excess'] = m.withdraw_p-m.withdraw_acc
    m['initial_gap'] = old.gap
    for name,x in zip(['old','scalar','shuffled','matched'],[old,scalar,sham,matched]):
        m['gain_'+name] = m.utility-x.utility
        m['brier_gain_'+name] = x.brier-m.brier
    m['selected'] = m.index.get_level_values(0).map(
        selection[selection.model=='context'].set_index('run').selected)
    m['null_pass'] = selection[selection.model=='null'].selected.sum()<=1
    m['detect'] = m.selected&(m.withdrawn>=20)&(m.excess>=.15)
    m['calibrate'] = ((m.gap<=.1)&(2*m.gap<=m.initial_gap)&
                      (m.brier_gain_old>0)&(m.brier_gain_shuffled>0))
    m['abstain'] = ((m.lost_withdraw>=.9)&(m.retained>=.99)&
                    (m.gain_old>0)&(m.utility>-m.cost))
    m['passed'] = m.detect&m.calibrate&m.abstain&m.null_pass
    m.to_csv(OUT/'criteria.csv')
    print(m[['withdrawn','excess','gap','lost_withdraw','retained','brier_gain_old',
             'gain_old','gain_matched','passed']].round(5).to_string())
    print(tables['pooled'][['group','policy','brier','lost_p','lost_withdraw','retained',
               'answered','errors','risk','utility']].round(6).to_string(index=False))


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    raw = outcomes(mode)
    report(pd.concat(frames(raw),ignore_index=True),validation())
