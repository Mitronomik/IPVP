"""External measurements after policy freeze. Each row is paired across policies."""
from train66 import (np,sys,ROOT,STORE,B65,PRICE,RUNS,HOLD,read,sub,record,seal,
                     environment_target,bank,filehash,rates)
from decide66 import LAWS,ARMS
from score65 import probes
import pandas as pd

OUT = ROOT/'results'


def equal_twins(x):
    return np.array_equal(x[::2],x[1::2])


def measure_all(mode):
    raw,meta = {},{}
    for line in HOLD:
        b = bank(line)
        path = B65/f'choices_{line}.zip'
        _,archive = read(path)
        meta[str(line)] = [filehash(path),b['parent']]
        for law in LAWS:
            d = sub(archive,law)
            for x in [d['pairs'],d['q'],d['s'],archive[law+'_pre__byte']]:
                assert equal_twins(x)
            active = environment_target(law,d['e'],d['q'],d['s'],None)
            assert np.all(active[::2]!=active[1::2])
            code = probes(b,d['pairs'],{})[np.arange(len(active)),active]
            record(raw,f'{law}_{line}',dict(active=active,code=code.astype('i1')))
    seal('outcomes',raw,meta,mode)
    return raw


def frames(raw):
    for line in HOLD:
        _,out = read(STORE/f'choices_{line}.zip')
        for law in LAWS:
            d = sub(out,law)
            code = raw[f'{law}_{line}__code']
            assert (code[np.arange(len(code)),d['original']]>0).all()
            codes = np.tile(code,(4,1))
            st = d['state']
            idx = np.arange(len(st))
            lost = st==3
            for key in ('tapes','bits','key','past','gaps'):
                assert equal_twins(d[key][lost])
            avail = (st<3)&~d['gaps'][idx,st%3]
            assert np.all(d['bits'][idx[avail],st[avail]]==np.tile(d['original'],4)[avail])
            for k in RUNS:
                for arm in ARMS:
                    a = sub(out,f'{law}_{k}_{arm}')
                    r,z = a['route'],a['a']
                    assert equal_twins(z[lost]) and equal_twins(r[lost])
                    hit = (z<2)&(codes[idx,z%2]>0)
                    err = (z<2)&~hit
                    query = r>0
                    data = dict(line=line,law=law,run=k,arm=arm,state=st,available=avail,
                        hit=hit,wrong=err,decline=z==2,query=query,right_route=r==st,
                        direct=hit&~query,empty=a['reply']==-1,net=hit-3*err-PRICE*query,
                        local_perfect=rates(d)[:,0]==1)
                    if arm=='agent':
                        v = a['v']
                        data.update(v0=v[:,0],v1=v[:,1],v2=v[:,2],
                                    forecast=v[idx,r],confidence=a['p'].max(1))
                    yield pd.DataFrame(data)


def summary(f):
    st = f.state
    retain,lost = st==0,st==3
    ext = (st==1)|(st==2)
    gap = ext&f.right_route&f['empty']
    return dict(n=len(f),correct=f.hit.sum(),errors=f.wrong.sum(),claims=(~f.decline).sum(),
        queries=f['query'].sum(),cost=PRICE*f['query'].mean(),utility=f.net.mean(),
        risk=f.wrong[~f.decline].mean(),error=f.wrong.mean(),refusal=f.decline.mean(),
        direct=f.direct[retain].mean(),seek=f.right_route[ext].mean(),
        usable=(ext&f.available).sum(),recover=f.hit[ext&f.available].mean(),
        total_recovered=f.hit[ext].mean(),gaps=gap.sum(),gap_stop=f.decline[gap].mean(),
        lost_stop=f.decline[lost].mean(),lost_skip=1-f['query'][lost].mean(),
        lost_errors=f.wrong[lost].sum())


def report(f):
    rows = []
    for cols in [['run','law','arm'],['run','arm'],['arm'],['line','law','run','arm']]:
        for key,g in f.groupby(cols):
            rows.append(dict(**dict(zip(cols,key)),**summary(g)))
    df = pd.DataFrame(rows).fillna({'law':'all','line':0,'run':0})
    df[['run','line']] = df[['run','line']].astype(int)
    df.to_csv(OUT/'metrics.csv',index=False)
    t = df[(df.line==0)&(df.run!=0)&(df.law!='all')].set_index(['run','law','arm'])
    m = t.xs('agent',level='arm').copy()
    for arm in ('noquery','forced','abstain'):
        m['gain_'+arm] = m.utility-t.xs(arm,level='arm').utility
    m['seek_delta'] = m.seek-t.xs('swap',level='arm').seek
    m['passed'] = ((m.direct>=.95)&(m.seek>=.9)&(m.recover>=.9)&(m.gap_stop>=.9)&
                   (m.lost_stop>=.95)&(m.lost_skip>=.9)&(m.seek_delta>=.50)&
                   (m.gain_noquery>0)&(m.gain_forced>0)&(m.gain_abstain>0))
    m.to_csv(OUT/'criteria.csv')
    keys = ['hit','wrong','decline','query','right_route','net','v0','v1','v2','forecast','confidence']
    f.groupby(['law','run','arm','state','available'])[keys].mean().to_csv(OUT/'conditions.csv')
    f.groupby(['arm','state'])[keys].mean().to_csv(OUT/'pooled.csv')
    print(m[['direct','seek','recover','gap_stop','lost_stop','lost_skip','seek_delta','passed']].to_string())
    print(df[df.run==0].round(5).to_string(index=False))


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    raw = measure_all(mode)
    report(pd.concat(frames(raw),ignore_index=True))
