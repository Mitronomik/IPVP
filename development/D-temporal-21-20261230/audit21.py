"""D-temporal-21. Rebuild all contrasts and profiles independently in event order."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy import stats

EQ = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-12,rtol=1.e-10,equal_nan=False)


def compare(expected,found,key='summary'):
    if isinstance(expected,dict):
        assert isinstance(found,dict) and expected.keys()==found.keys(),key
        return sum(compare(v,found[k],key+'.'+k) for k,v in expected.items())
    if isinstance(expected,list):
        assert isinstance(found,list) and len(expected)==len(found),key
        return sum(compare(v,found[i],key+'['+str(i)+']') for i,v in enumerate(expected))
    if type(expected) in (str,int,bool):
        assert type(found) is type(expected) and found==expected,key
    else:
        assert type(found) is float,key
        close(expected,found)
    return 1


def contrast(values,groups):
    mu = float(np.mean(values))
    if np.min(values)==np.max(values):
        low = high = mu
        p = float(mu==0.)
    else:
        low,high = stats.t.interval(.95,df=len(values)-1,loc=mu,scale=stats.sem(values))
        p = stats.ttest_1samp(values,0).pvalue
    means = [np.mean([v for v,s in zip(values,groups,strict=True) if s==g])
             for g in sorted(set(groups))]
    return dict(mean=mu,low=low,high=high,p=p,series=means,
                positive=int(np.count_nonzero(values>0)),
                negative=int(np.count_nonzero(values<0)),lines=len(values))


def adjust(table):
    seq = sorted(table,key=lambda k:table[k]['p'])
    scores = np.maximum.accumulate([table[k]['p']*(len(seq)-i) for i,k in enumerate(seq)])
    for name,q in zip(seq,scores):
        r = table[name]
        r['holm'] = min(1.,q)
        r['passed'] = bool(q<=.05 and r['low']>0 and np.count_nonzero(np.array(r['series'])>0)>=3)
    return all(r['passed'] for r in table.values())


COLUMNS = ['full','always','never']
LABELS = ['restore','distort','stable']
EFFECTS = ['reduce','reuse','vs_always','vs_never','force_read','force_hold']
PHASES = ['drop','return']
WINDOWS = dict(before=-6,early=0,late=6)


def classify(seq):
    records = []
    out = []
    for c in seq:
        if not records:
            state = 0
        elif records[-1]==c:
            state = 1
        else:
            state = 3 if len(records)>=2 and records[-2]==c else 2
        if state!=1:
            records.append(c)
        out.append(state)
    return out


def replay(src,base):
    nr,worlds,steps = 128,3,48
    names = src['modes'].tolist()
    columns = [names.index(k) for k in COLUMNS]
    d = {k:src[k].copy() for k in ('bounds','cause','witness','cue','high','honest')}
    d['ids'] = src['seeds'].copy()
    for k in ('J','route','action'):
        d[k] = src[k][...,columns]
    d['stage'] = np.array([classify(row) for row in d['cause']])
    d['alternatives'] = np.empty((nr,worlds,steps,2),int)
    d['local'] = np.empty((nr,worlds,steps,2),float)
    for i in range(nr):
        assert tuple(d['ids'][i])==(base+i//32,i%32)
        a,b = d['bounds'][i]
        assert 11<=a<=15 and 29<=b<=34
        for array in ('J','action','cue','honest','route'):
            EQ(d[array][i,0,:b],d[array][i,1,:b])
            EQ(d[array][i,2,:a],d[array][i,1,:a])
        for w in range(worlds):
            actual = [0]*3
            purchases = [0]*3
            for t in range(steps):
                key = i,w,t
                assert d['high'][key]==(w==2 or t<a or (w==0 and t>=b))
                if not t:
                    assert d['cue'][key]==-1 and not d['honest'][key]
                else:
                    assert (d['cue'][key]==d['witness'][i,t-1])==d['honest'][key]
                    proposed = src['proposal'][key][1]
                    assert 0<proposed<=src['width'][i] or proposed in (7,8)
                    assert d['cue'][key]==(proposed-6 if proposed>=7 else 0)
                before = actual[0]
                full_q = d['route'][key][0]
                for k,q in enumerate(d['route'][key]):
                    if k==1:
                        assert q==int(t>0)
                    elif k==2:
                        assert q!=1
                    assert 0<=q<=4 and (t or q!=1)
                    paid = q in (2,3,4)
                    purchases[k] += int(paid)
                    candidate = src['proposal'][key][q]
                    previous = actual[k]
                    if q and candidate!=-1:
                        actual[k] = candidate
                    fee = .0006 if paid else 0.
                    repair = .00025 if previous!=actual[k] else 0.
                    value = src['loss'][i,t,actual[k]]+fee+repair
                    assert actual[k]==d['action'][key][k]
                    assert abs(value-d['J'][key][k])<1e-13
                for j,policy in enumerate((1,0)):
                    replace = t and full_q in (0,1)
                    alt = (src['proposal'][key][1] if policy else before) if replace else actual[0]
                    d['alternatives'][key][j] = alt
                    value = src['loss'][i,t,alt]
                    if full_q>=2:
                        value += .0006
                    if before!=alt:
                        value += .00025
                    d['local'][key][j] = value
            assert max(purchases)<=16
    return d


def tabulate(d,keys):
    total = len(keys)
    counts = dict(lines=len(set(i for i,_,_ in keys)),events=total)
    if not keys:
        return counts
    rr = [k for k in keys if d['route'][k][0]==1]
    matches = {k for k in keys if d['cue'][k]==d['cause'][k[0],k[2]]}
    counts.update(read=len(rr),paid=sum(int(d['route'][k][0]>=2) for k in keys),
                  faithful=sum(int(d['honest'][k]) for k in keys),
                  correct_cue=len(matches),read_correct=len(matches.intersection(rr)),
                  J={name:float(np.mean([d['J'][k][p] for k in keys])) for p,name in enumerate(COLUMNS)})
    return counts


def rebuild(d):
    windows = {}
    for z,label in enumerate(PHASES):
        windows[label] = {}
        for tag,offset in WINDOWS.items():
            windows[label][tag] = {}
            for w,name in enumerate(LABELS):
                keys = [(i,w,k+offset+j) for i,k in enumerate(d['bounds'][:,z]) for j in range(6)]
                windows[label][tag][name] = tabulate(d,keys)
    contexts = {}
    for v,label in enumerate(('repeat','change','return'),1):
        contexts[label] = {}
        for g,high in [('H',True),('L',False)]:
            keys = [(i,w,k) for i,k in zip(*np.where(d['stage']==v)) for w in range(3)
                    if d['high'][i,w,k]==high]
            contexts[label][g] = tabulate(d,keys)
    adjustments = np.zeros((128,6))
    changes = {EFFECTS[k]:0 for k in (0,1,4,5)}
    use = d['route'][...,0]==1
    for i,(a,b) in enumerate(d['bounds']):
        for z,(good,base,focus) in enumerate(((2,a,1),(0,b,0))):
            span = slice(base+6,base+12)
            u = use[i,good,span]
            v = use[i,1,span]
            changes[EFFECTS[z]] += int(any(u!=v))
            adjustments[i,z] = u.mean()-v.mean()
            x = d['action'][i,focus,span,0]
            y = d['alternatives'][i,focus,span,z]
            changes[EFFECTS[z+4]] += int(any(x!=y))
            jf = d['J'][i,focus,span,0]
            adjustments[i,z+2] = np.mean(d['J'][i,focus,span,z+1]-jf)
            adjustments[i,z+4] = np.mean(d['local'][i,focus,span,z]-jf)
    d['contrast'] = adjustments
    tests = {k:contrast(adjustments[:,j],d['ids'][:,0]) for j,k in enumerate(EFFECTS)}
    main = {k:tests[k] for k in EFFECTS[:2]}
    ctrl = {k:tests[k] for k in EFFECTS[2:]}
    primary = adjust(main) and all(changes[k]>=12 for k in EFFECTS[:2])
    practical = adjust(ctrl) and primary and all(changes[k]>=12 for k in EFFECTS[4:])
    return dict(primary=primary,practical=practical,coverage=changes,main=main,
                controls=ctrl,profile=windows,by_cause=contexts)


def check(root,out):
    summary = dict(inputs={},modes=COLUMNS,worlds=LABELS,contrasts=EFFECTS,
                   minimum=12,offsets=WINDOWS)
    for name,base in [('test',211101),('confirm',211201)]:
        path = root/(name+'.npz')
        summary['inputs'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as f:
            d = replay(dict(f),base)
        summary[name] = rebuild(d)
        with np.load(out/path.name,allow_pickle=False) as data:
            assert set(data)==set(d)
            for k,values in d.items():
                if values.dtype.kind=='f':
                    close(values,data[k])
                else:
                    EQ(values,data[k])
        print(name,'18432 temporal states, 55296 policy decisions, 36864 local alternatives verified')
    for k in ('primary','practical'):
        summary[k] = all(summary[n][k] for n in ('test','confirm'))
    summary['passed'] = summary['practical']
    count = compare(summary,json.loads((out/'summary.json').read_text()))
    print('12 contrasts and',count,'summary fields checked')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit21.py LIFE_RESULTS RESULTS')
    check(Path(sys.argv[1]),Path(sys.argv[2]))
