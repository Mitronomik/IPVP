"""Audit D-temporal-17 from Life trajectories, without importing analysis code."""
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


LABELS = ['full','blank','shuffle','direct','fixed']
NAMES = ['short_same','short_change','long_same','long_change']
COLS = (0,2,3,6,7)


def verify_path(rows,pauses,initial,policy,predictions):
    n = initial
    written = []
    for pos,(row,delay,score) in enumerate(zip(rows,pauses,predictions,strict=True)):
        start,finish,arm,action,write,key,src = row[:7]
        assert start==n and finish==n+3*action and finish<=12
        assert write in (0,1) and action in (0,1) and arm in (0,1,2)
        assert arm==2 or action==arm
        if n==12 or policy=='fixed':
            assert arm==0
        elif policy=='direct':
            assert arm==score[:2].argmax()
        elif pos==0:
            assert arm==2
        else:
            assert arm==score.argmax()
        reserved = policy not in ('blank','fixed')
        assert not write or (reserved and pos<4)
        if written:
            assert key in written and src in written
            if policy=='shuffle':
                assert src==written[(written.index(key)+1)%len(written)]
            else:
                assert src==key
        else:
            assert key==src==-1
        if write:
            written.append(pos)
        bill,updates,probe,interval,cache = row[11:]
        assert interval==delay*1200*n*(n+6)
        assert cache==4000*(key>=0)+8000*write
        cost = 1360*(n+3)*(n+9)+1600*n*(n+6)
        assert probe==cost*(arm==2)
        unit = 1200*finish*(finish+6)
        balance = 810000-12000*reserved-probe-updates*unit
        assert updates==int(updates)>0 and 0<=balance<unit
        assert bill==120000+cache+probe+interval+updates*unit
        n = finish


def recover(path):
    ids = np.asarray([[s,i] for s in range(171101,171105) for i in range(32)])
    with np.load(path,allow_pickle=False) as src:
        EQ(src['seeds'],ids)
        law,delay = src['law'],src['gap']
        log,pred = src['log'],src['scores']
    assert law.shape==delay.shape==(128,5)
    assert log.shape==(128,9,5,16) and pred.shape==(128,9,5,3)
    assert np.isfinite(log).all() and np.isfinite(pred).all() and (log[...,9:]>=0).all()
    assert np.isin(law,[0,1]).all() and not delay[:,0].any()
    slots = np.empty((128,4),int)
    active = np.empty_like(slots)
    cells = np.empty((128,4,5,16))
    for i,(_,no) in enumerate(ids):
        for j,k in enumerate(COLS):
            verify_path(log[i,k],delay[i],3 if no%2==0 else 6,LABELS[j],pred[i,k])
        for c,(length,change) in enumerate([(1,0),(1,1),(4,0),(4,1)]):
            p, = [j for j in range(1,5) if delay[i,j]==length and (law[i,j]!=law[i,j-1])==change]
            slots[i,c],active[i,c] = p,law[i,p]
            cells[i,c] = log[i,list(COLS),p]
    loss = .8*cells[...,9]+.2*cells[...,10]+5.e-10*cells[...,11]
    return ids,slots,active,cells,loss


def build(path):
    ids,slot,law,cells,loss = recover(path)
    gain = np.empty((128,2,4))
    panels,coverage,guard,main,controls = {},{},{},{},{}
    for c,label in enumerate(NAMES):
        panel = {}
        for j,policy in enumerate(LABELS):
            z = cells[:,c,j]
            panel[policy] = dict(loss=loss[:,c,j].mean(),current=z[:,9].mean(),
                                 old=z[:,10].mean(),mac=z[:,11].mean(),
                                 trials=int(np.count_nonzero(z[:,2]==2)),
                                 growth=int(np.count_nonzero(z[:,3])),
                                 writes=int(np.count_nonzero(z[:,4])),
                                 reads=int(np.count_nonzero(z[:,5]!=-1)),
                                 displaced=int(np.count_nonzero(z[:,5]!=z[:,6])))
        panels[label] = panel
    for d,tag in enumerate(['short_','long_']):
        a,b = 2*d,2*d+1
        def count_pair(mask):
            return int(np.count_nonzero(mask[:,a]|mask[:,b]))
        coverage[tag+'read'] = count_pair(cells[:,:,0,5]!=-1)
        coverage[tag+'displaced'] = count_pair(cells[:,:,2,5]!=cells[:,:,2,6])
        old = cells[:,a,:,10]+cells[:,b,:,10]
        guard[tag[:-1]] = bool(old[:,0].mean()<=1.05*old[:,4].mean())
        for j,key in enumerate(LABELS[1:],1):
            values = (loss[:,a,j]+loss[:,b,j])*.5-(loss[:,a,0]+loss[:,b,0])*.5
            gain[:,d,j-1] = values
            stats_for_pair = contrast(values,ids[:,0])
            if j<3:
                main[tag+key] = stats_for_pair
                diff = (cells[:,:,0,2]!=cells[:,:,j,2])|(cells[:,:,0,3]!=cells[:,:,j,3])
                coverage[tag+key] = count_pair(diff)
            else:
                controls[tag+key] = stats_for_pair
    ok = adjust(main) and all(v>=12 for v in coverage.values())
    practical = adjust(controls) and ok and all(guard.values())
    change = {key:gain[:,1,j].mean()-gain[:,0,j].mean() for j,key in enumerate(LABELS[1:])}
    summary = dict(modes=LABELS,cells=NAMES,panels=panels,long_minus_short=change,
                   guard=guard,main=main,controls=controls,coverage=coverage,primary=ok,
                   practical=practical,inputs={path.name:hashlib.sha256(path.read_bytes()).hexdigest()})
    return summary,dict(ids=ids,slot=slot,law=law,loss=loss,gain=gain)


def verify(root,out):
    expected,recovered = build(root/'test.npz')
    with np.load(out/'paired.npz',allow_pickle=False) as stored:
        assert set(stored.files)==set(recovered)
        for k,v in recovered.items():
            EQ(stored[k],v,strict=True)
    total = compare(expected,json.loads((out/'summary.json').read_text()))
    print('128 lineages, 512 matched transition cells, 3200 decision and budget records verified')
    print('All 5 arrays, 8 contrasts and',total,'summary entries verified')
    print('Primary',expected['primary'],'practical',expected['practical'],'PASS audit')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit17.py LIFE_RESULTS RESULTS')
    verify(*map(Path,sys.argv[1:]))
