"""Measure future answers after choices are locked. Never feed their outcomes back."""
import pandas as pd
from train70 import (sys,np,ROOT,STORE,FEE,HOLD,RUNS,LAWS,T,SIZE,CAP,sub,
                     read,seal,filehash,record,decode,COPIES,HISTORY)
from decide70 import M,WORLDS,POLICIES,Plan,bank,environment_target,probes
from decide69 import GRID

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
            rng = np.random.default_rng([7005,line,j])
            coin = rng.integers(2,size=(M,T,SIZE),dtype='i1')
            uniform = rng.random((M,T,SIZE))
            record(raw,f'{line}_{law}',dict(active=y,code=c,coin=coin,uniform=uniform))
            meta[path.stem] = filehash(path)
    seal('outcomes',raw,meta,mode)
    return raw


def selection():
    rows = []
    for k in RUNS:
        for tag in HISTORY:
            _,d = read(STORE/f'fit_{k}_{tag}.zip')
            for j,name in enumerate(COPIES):
                w = sub(d,name)
                _,table,e = decode(w)
                starts = []
                for token in (0,1):
                    plan = Plan(w,token)
                    starts.append(np.interp(plan.init,GRID,plan.delta[0,CAP]))
                rows.append(dict(run=k,history=tag,model=name,selected=d['choice'][0]==j,
                     at=int(w['at'][0]) if j else 0,score=d['scores'][j],paid=w['gain'].mean(),
                     masked=w['masked'].mean(),info=w['mean'][1],vs_old=w['mean'][2],
                     low_zero=w['lower'][0],low_info=w['lower'][1],low_old=w['lower'][2],
                     first_slow=starts[0],first_fast=starts[1],e0=e[0],e1=e[1],
                     memory_slow=table[0,2]-table[0,1],memory_fast=table[1,2]-table[1,1]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'selection.csv',index=False)
    return df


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
                for wi,world in enumerate(WORLDS):
                    tok = wi%2
                    if wi<2:
                        y = np.where(out['state'][tok,:,:,None],truth['active'][idx],truth['coin'])
                    else:
                        y = answer^(truth['uniform']>=d['p'][tok])
                    hit = truth['code'][idx,y,answer]>0
                    for policy in POLICIES:
                        a = sub(out,f'{k}_{world}_{policy}')
                        q = a['used'].sum(1)
                        give = a['give']
                        assert np.all(q<=CAP)
                        reward = (give*(4*hit.sum(2)-3*SIZE)).sum(1)-FEE*q
                        rows.append(dict(line=line,run=k,law=law,world=world,policy=policy,
                            episodes=M,started=(q>0).sum(),probes=q.sum(),maximum=q.max(),
                            changes=(give[:,1:]!=give[:,:-1]).any(1).sum(),
                            claims=give.sum()*SIZE,errors=(give[:,:,None]&~hit).sum(),
                            correct_all=hit.sum(),net=reward.sum(),
                            brier=((a['prob'][:,:,None].astype(float)-hit)**2).mean()))
    return pd.DataFrame(rows)


def aggregate(x,keys):
    op = {k:'sum' for k in ('episodes','started','probes','changes','claims','errors','correct_all','net')}
    t = x.groupby(keys).agg(**{k:(k,v) for k,v in op.items()},
                            maximum=('maximum','max'),brier=('brier','mean')).reset_index()
    return derive(t)


def derive(t):
    t = t.copy()
    t['n'] = t.episodes*T*SIZE
    t['rate'] = t.started/t.episodes
    t['mean_probes'] = t.probes/t.episodes
    t['switch'] = t.changes/t.episodes
    t['coverage'] = t.claims/t.n
    t['accuracy'] = 1-t.errors/t.claims.replace(0,np.nan)
    t['utility'] = t.net/t.n
    return t


def criteria(df,runs,sel):
    lines = df[df.world.isin(WORLDS[:2])].pivot_table(index=['run','law','line'],
                  columns='policy',values='utility').reset_index()
    for pol in POLICIES:
        if pol!='agent':
            lines['gain_'+pol] = lines.agent-lines[pol]
    lines.to_csv(OUT/'paired.csv',index=False)
    rows = []
    for (k,law),part in runs.groupby(['run','law']):
        t = part.set_index(['world','policy'])
        active = t.xs('agent',level='policy')
        natural = active.loc[list(WORLDS[:2])]
        null = active.loc[list(WORLDS[2:])]
        base = t.xs('old',level='policy')
        g = lines[(lines.law==law)&(lines.run==k)]
        s = sel[sel.run==k]
        old = s[(s.history=='real')&(s.model=='old')].iloc[0]
        real = s[(s.history=='real')&s.selected].iloc[0]
        control = s[(s.history=='permuted')&s.selected].iloc[0]
        delta = null.utility-base.loc[null.index].utility
        detection = (base.started.sum()==0 and old['info']<=0 and real.score>0
                    and min(real.first_slow,real.first_fast)>0 and max(old.first_slow,old.first_fast)<0)
        restart = natural.rate.min()>=.9 and natural.loc['fast','switch']>=.4
        value = (natural.utility.min()>0 and g.gain_old.mean()>=.10 and (g.gain_old>0).sum()>=8
                and g.gain_one.mean()>0 and g.gain_front.mean()>0)
        quiet = control.model=='old' and null.rate.max()<=.05 and delta.min()>=-.01
        status = detection and restart and value and quiet if k in STALLED else g.gain_old.mean()>=-.02
        rows.append(dict(run=k,law=law,cohort='stalled' if k in STALLED else 'active',
             old_info=old['info'],selected=real.model,initial_min=min(real.first_fast,real.first_slow),
             min_start=natural.rate.min(),fast_changes=natural.loc['fast','switch'],
             min_utility=natural.utility.min(),utility=g.agent.mean(),gain=g.gain_old.mean(),
             win_lines=(g.gain_old>0).sum(),vs_one=g.gain_one.mean(),vs_front=g.gain_front.mean(),
             vs_periodic=g.gain_periodic.mean(),vs_adam=g.gain_adam.mean(),
             null_choice=control.model,null_start=null.rate.max(),null_min_gain=delta.min(),
             passed=status and part.maximum.max()<=CAP))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'criteria.csv',index=False)
    print(result.round(5).to_string(index=False))


def report(raw):
    sel = selection()
    d = evaluate(raw)
    runs = aggregate(d,['run','law','world','policy'])
    runs.to_csv(OUT/'runs.csv',index=False)
    df = derive(d)
    df.to_csv(OUT/'lines.csv',index=False)
    d['cohort'] = np.where(d.run.isin(STALLED),'stalled','active')
    d['condition'] = np.where(d.world.isin(WORLDS[:2]),'natural','independent')
    summary = aggregate(d,['cohort','condition','policy'])
    summary.to_csv(OUT/'pooled.csv',index=False)
    print(summary[summary.cohort=='stalled'][['condition','policy','mean_probes','rate','switch',
                'coverage','accuracy','utility']].round(5).to_string(index=False))
    criteria(df,runs,sel)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    report(outcomes(mode))
