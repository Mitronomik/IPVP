"""Audit published D-routing-17 results directly from Life-H17 line records."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats

EQ = np.testing.assert_array_equal


def near(a,b,key):
    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-10,equal_nan=False,err_msg=key)


def compare(expected,found,key='summary'):
    if isinstance(expected,dict):
        assert isinstance(found,dict) and expected.keys()==found.keys(),key
        return sum(compare(v,found[k],key+'.'+k) for k,v in expected.items())
    if isinstance(expected,list):
        assert isinstance(found,list) and len(expected)==len(found),key
        return sum(compare(v,found[i],key+'.'+str(i)) for i,v in enumerate(expected))
    if type(expected) in (bool,int,str,type(None)):
        assert type(found) is type(expected) and found==expected,key
    else:
        assert type(found) is float,key
        near(expected,found,key)
    return 1


def family(gains):
    results = {}
    for key,v in gains.items():
        avg = v.mean()
        if np.unique(v).size<2:
            p,lo,hi = float(avg==0),avg,avg
        else:
            t = stats.ttest_1samp(v,popmean=0)
            p = t.pvalue
            lo,hi = t.confidence_interval(.95)
        results[key] = dict(mean=avg,low=lo,high=hi,p=p,
                            series=[a.mean() for a in np.split(v,4)],
                            wins=int(np.count_nonzero(v>0)),losses=int(np.count_nonzero(v<0)))
    raw = np.array([s['p'] for s in results.values()])
    ids = np.argsort(raw)
    adjusted = np.maximum.accumulate(raw[ids]*np.arange(len(ids),0,-1)).clip(max=1)
    for result,p in zip(results.values(),adjusted[np.argsort(ids)],strict=True):
        result.update(holm=p,passed=bool(p<=.05 and result['low']>0 and
                                         np.count_nonzero(np.array(result['series'])>0)>=3))
    return results


def scan(root):
    with np.load(root/'test.npz',allow_pickle=False) as archive:
        d = {k:archive[k] for k in ('seeds','gap','law','scores','prior','log')}
    assert all(np.isfinite(v).all() for v in d.values())
    ids = d['seeds']
    EQ(ids[:,0],np.repeat(np.arange(171101,171105),32))
    EQ(ids[:,1],np.tile(np.arange(32),4))
    policies = dict(full=0,frozen=4,lag=5,direct=6,fixed=7,allT=8)
    measures = {}
    paths = {}
    for name,i in policies.items():
        rec = d['log'][:,i]
        paths[name] = rec[...,2]
        costs = np.zeros((128,5,3))
        freq = np.zeros((5,3),dtype=int)
        widths = np.zeros(4,dtype=int)
        decisions = np.zeros(2,dtype=int)
        forced = 0
        for line in range(128):
            n = 3+3*(line%2)
            cells = set()
            combos = sorted(zip(d['gap'][line,1:],np.diff(d['law'][line])!=0))
            assert combos==[(1,False),(1,True),(4,False),(4,True)]
            for t,event in enumerate(rec[line]):
                width,end,arm,action,write,key,answer = event[:7]
                assert width==n and action in (0,1) and write in (0,1) and key==answer
                assert (key==-1 and not cells) or key in cells
                if write:
                    assert t<4
                    cells.add(t)
                if n==12:
                    forced += 1
                if n==12 or name=='fixed':
                    route = 0
                elif name=='allT' or (t==0 and name!='direct'):
                    route = 2
                else:
                    allowed = range(2 if name=='direct' else 3)
                    route = max(allowed,key=lambda j:d['scores'][line,i,t,j])
                assert route==arm
                if route==2:
                    decisions[int(action)] += 1
                else:
                    assert route==action
                freq[t,route] += 1
                u,v = n*(6+n),(n+3)*(n+9)
                fee = int(route==2)*(1600*u+1360*v)
                extra = 1200*u*d['gap'][line,t]
                reserve = (name!='fixed')*12000
                memory = 8000*write+4000*(key>=0)
                step = 1200*(v if action else u)
                tariff = event[11]
                assert event[12]==int(event[12]) and 0<=event[12]
                assert 0<=(810000-reserve-fee-event[12]*step)<step
                assert event[13]==fee and event[14]==extra and event[15]==memory
                assert tariff==event[12]*step+120000+memory+extra+fee
                n += int(action)*3
                assert end==n and n in (3,6,9,12)
                costs[line,t] = [.8*event[9],.2*event[10],5.e-10*tariff]
            widths[n//3-1] += 1
        measures[name] = (costs,dict(by_fork=freq.tolist(),forced=forced,later_T=int(freq[1:,2].sum()),
                      free_F=int(freq[1:,0].sum())-forced,free_G=int(freq[1:,1].sum()),
                      after_T=decisions.tolist(),final_widths=widths.tolist(),
                      mean_old_late=rec[:,3:,10].mean(),mean_cost=rec[...,11].mean(),
                      T_cost=rec[...,13].mean()))
    for i in [4,5]:
        for k in ('scores','prior'):
            EQ(d[k][:,0,0],d[k][:,i,0])
        EQ(d['log'][:,0,0,:4],d['log'][:,i,0,:4])
    return d,paths,measures


def rebuild(d,paths,measures):
    counts = {k:[0,set()] for k in ('T','D','add_T','drop_T','revised','frozen','lag')}
    def note(s,k):
        counts[k][0] += 1
        counts[k][1].add(s)
    differences = {'frozen':[0]*6,'lag':[0]*6}
    for line in range(128):
        for t in range(1,5):
            if d['log'][line,0,t,0]==12:
                continue
            paid = paths['full'][line,t]==2
            note(line,'T' if paid else 'D')
            pred = d['prior'][line,0,t]
            if paid!=(pred[2]>max(pred[:2])):
                note(line,'revised')
                note(line,'add_T' if paid else 'drop_T')
            for k,i in [('frozen',4),('lag',5)]:
                if d['log'][line,i,t,0]<12 and paid!=(paths[k][line,t]==2):
                    note(line,k)
        for k in differences:
            first = next((t+1 for t in range(5) if paths[k][line,t]!=paths['full'][line,t]),0)
            differences[k][first] += 1
    enough = all(counts[k][0]>=16 for k in ['T','D']) and all(
             len(counts[k][1])>=8 for k in ('T','D','revised','frozen','lag'))
    hist = {k:dict(n=n,lines=len(v)) for k,(n,v) in counts.items()}
    parts = {k:v[0] for k,v in measures.items()}
    info = {k:v[1] for k,v in measures.items()}
    paired,contrib = {},{}
    for prefix,start,rivals in [('late_',3,['frozen','lag']),
                                  ('all_',0,['frozen','lag','direct','fixed','allT'])]:
        for k in rivals:
            a,b = parts[k][:,start:],parts['full'][:,start:]
            # Reproduce summation order for counts of exact ties.
            per = np.stack([(m.mean(0)-n.mean(0)).sum() for m,n in zip(a,b,strict=True)])
            near(per,(a.sum(-1)-b.sum(-1)).mean(1),k)
            paired[prefix+k] = per
            contrib[prefix+k] = (a-b).mean(axis=(0,1)).tolist()
    main = family({k[5:]:v for k,v in paired.items() if k.startswith('late_')})
    controls = family({k[4:]:v for k,v in paired.items() if k.startswith('all_')})
    retention = bool(info['full']['mean_old_late']<=1.05*info['frozen']['mean_old_late'])
    primary = enough and all(r['passed'] for r in main.values())
    practical = primary and retention and all(r['passed'] for r in controls.values())
    return dict(primary=primary,practical=practical,retention=retention,main=main,
                controls=controls,coverage=hist,enough=enough,policies=info,
                first_difference=differences,contributions=contrib),paired


def audit(src,out):
    d,paths,measures = scan(Path(src))
    report,paired = rebuild(d,paths,measures)
    out = Path(out)
    with (out/'paired.csv').open(newline='') as stream:
        r = csv.DictReader(stream)
        assert r.fieldnames==['seed','line',*paired.keys()]
        rows = list(r)
    EQ([[int(row[k]) for k in ('seed','line')] for row in rows],d['seeds'])
    for k,values in paired.items():
        near(values,[float(row[k]) for row in rows],k)
    n = compare(report,json.loads((out/'summary.json').read_text()))
    print('128 lineages, 6 policies, 3840 routing choices and tariffs verified')
    print('128 paired records, 7 tests,',n,'summary fields matched')
    print('PASS. Primary',report['primary'],'practical',report['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit17.py LIFE_RESULTS OWN_RESULTS')
    audit(*sys.argv[1:])
