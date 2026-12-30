"""Measure future versions after the decisions have been committed."""
import pandas as pd
from train68 import (np,sys,ROOT,STORE,PRICE,HOLD,RUNS,WIDTH,FEE,LAWS,sub,
                     read,seal,filehash,record,bank,environment_target)
from decide68 import GROUPS,POLICIES,BLOCKS
from score65 import probes

OUT = ROOT/'results'


def outcomes(mode):
    raw,meta = {},{}
    for line in HOLD:
        path = STORE/f'choices_{line}.zip'
        _,d = read(path)
        b = bank(line)
        meta[str(line)] = [filehash(path),b['parent']]
        for law in LAWS:
            a = sub(d,law)
            ix = a['future'].reshape(-1)
            y = environment_target(law,a['e'][ix],a['q'][ix],a['s'][ix],None)
            assert np.all(y[::2]!=y[1::2])
            c = probes(b,a['pairs'][ix],{})
            record(raw,f'{law}_{line}',dict(active=y.reshape(BLOCKS,-1),
                   code=c.astype('i1').reshape(BLOCKS,2*WIDTH,2,2)))
    seal('outcomes',raw,meta,mode)
    return raw


def learning():
    rows = []
    for k in RUNS:
        for stage in ('judge','planner'):
            _,w = read(STORE/f'{stage}_{k}.zip')
            t = sub(w,'trial')
            for i,world in enumerate(GROUPS[:3]):
                ix = t['mode']==i
                count = (t['code'][ix]>=0).sum()
                rows.append(dict(run=k,stage=stage,world=world,episodes=ix.sum(),
                   requested=t['paid'][ix].sum(),audits=count,fee=FEE*count,
                   future_probes=ix[t['ep']].sum()))
    pd.DataFrame(rows).to_csv(OUT/'learning.csv',index=False)


def episodes(raw):
    for line in HOLD:
        _,out = read(STORE/f'choices_{line}.zip')
        for law in LAWS:
            env = sub(out,law)
            flip = env['flip'][env['future']]
            active = raw[f'{law}_{line}__active']
            c = raw[f'{law}_{line}__code']
            for k in RUNS:
                for group in GROUPS:
                    d = sub(out,f'{law}_{k}_{group}')
                    z = d['a']
                    dispute = d['reopen']
                    old = (z!=2)&~dispute
                    y = active^(flip&dispute) if group in ('blind','shift') else active
                    hit = c[*np.indices(y.shape),y,z%2]>0
                    requests = (d['request']>0).sum(1)
                    for pol in POLICIES:
                        add = d[pol]
                        assert not (add&~dispute).any()
                        answered = old|add
                        err = answered&~hit
                        if pol in ('agent','swap'):
                            audits = (d['code']>=0).sum(1)
                            ask = d['route']==2
                        elif pol=='always':
                            audits = (d['all_code']>=0).sum(1)
                            ask = np.ones(BLOCKS,dtype=bool)
                        else:
                            audits = np.zeros(BLOCKS,dtype=int)
                            ask = np.zeros(BLOCKS,dtype=bool)
                        for i in range(BLOCKS):
                            yield dict(line=line,run=k,law=law,episode=i,world=group,policy=pol,
                                n=2*WIDTH,disputed=dispute[i].sum(),valid=(dispute[i]&hit[i]).sum(),
                                restored=add[i].sum(),right=(add[i]&hit[i]).sum(),
                                answers=answered[i].sum(),errors=err[i].sum(),requests=requests[i],
                                ask=int(ask[i]),audits=audits[i])


def summarize(df,keys):
    s = df.groupby(keys)
    m = s[['n','disputed','valid','restored','right','answers','errors','requests','ask','audits']].sum()
    m['episodes'] = s.size()
    m['audit_rate'] = m.ask/m.episodes
    m['restore_rate'] = m.restored/m.disputed.replace(0,np.nan)
    m['recovery'] = m.right/m.valid.replace(0,np.nan)
    m['precision'] = m.right/m.restored.replace(0,np.nan)
    m['risk'] = m.errors/m.answers
    m['coverage'] = m.answers/m.n
    m['audit_cost'] = 2*FEE*m.audits/m.n
    m['utility'] = (m.answers-4*m.errors-PRICE*m.requests)/m.n-m.audit_cost
    return m.reset_index()


def criteria(runs):
    t = runs.set_index(['world','policy','run','law']).sort_index()
    def get(group,pol='agent'):
        return t.loc[(group,pol)]
    a,b,c = [get(g) for g in GROUPS[:3]]
    m = pd.DataFrame(dict(clean_audit=a.audit_rate,noise_audit=b.audit_rate,
        recovery=b.recovery,precision=b.precision,blind_stop=1-c.restore_rate,
        contrast=b.restore_rate-c.restore_rate,clean_delta=a.utility-get('clean','keep').utility,
        blind_delta=c.utility-get('blind','keep').utility))
    diff = get('noise','reopen').utility-get('noise','keep').utility
    m['available_gain'] = diff
    m['restored_gain'] = (b.utility-get('noise','keep').utility)/diff
    for p in POLICIES[1:]:
        m['gain_'+p] = sum(get(g).utility-get(g,p).utility for g in GROUPS[:3])/3
    m['audit_ok'] = (m.clean_audit<=.20)&(m.noise_audit>=.80)
    m['restore_ok'] = (m.recovery>=.85)&(m.precision>=.90)
    m['control_ok'] = (m.blind_stop>=.90)&(m.contrast>=.70)
    m['utility_ok'] = ((diff>0)&(m.restored_gain>=.75)&(m.clean_delta>=-.02)&
                       (m.blind_delta>=-.04)&(m.gain_keep>0)&(m.gain_reopen>0)&(m.gain_free>0))
    m['passed'] = m.audit_ok&m.restore_ok&m.control_ok&m.utility_ok
    m.to_csv(OUT/'criteria.csv')
    print(m[['clean_audit','noise_audit','recovery','precision','blind_stop','contrast',
             'restored_gain','blind_delta','passed']].round(5).to_string())


def report(raw):
    learning()
    e = pd.DataFrame(episodes(raw))
    e.to_csv(OUT/'episodes.csv',index=False)
    for name,keys in [('pooled',[]),('runs',['run','law']),('lines',['line','law'])]:
        m = summarize(e,keys+['world','policy'])
        m.to_csv(OUT/(name+'.csv'),index=False)
        if name=='runs':
            criteria(m)
        if name=='pooled':
            print(m[['world','policy','audits','restore_rate','recovery','precision',
                     'answers','errors','utility']].round(5).to_string(index=False))


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    report(outcomes(mode))
