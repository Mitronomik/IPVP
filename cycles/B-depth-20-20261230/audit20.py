"""Audit B-depth-20 by explicit archive traversal and independent arithmetic."""
import csv
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys
import numpy as np
from scipy import stats


def check(actual,expected):
    if isinstance(expected,dict):
        assert isinstance(actual,dict) and set(actual)==set(expected)
        for k,x in expected.items():
            check(actual[k],x)
    elif isinstance(expected,list):
        assert isinstance(actual,list) and len(actual)==len(expected)
        for a,b in zip(actual,expected):
            check(a,b)
    elif isinstance(expected,float):
        assert isinstance(actual,float) and abs(actual-expected)<1.e-10,(actual,expected)
    else:
        assert type(actual)==type(expected) and actual==expected,(actual,expected)


def family(lines):
    out = {}
    groups = len(next(iter(lines.values())))//4
    for name,y in lines.items():
        assert len(y)==groups*4
        m = mean(y)
        se = stdev(y)/sqrt(len(y))
        if se:
            p = float(stats.ttest_1samp(y,popmean=0).pvalue)
            lo,hi = stats.t.interval(.95,df=len(y)-1,loc=m,scale=se)
        else:
            p = float(m==0.)
            lo = hi = m
        out[name] = dict(mean=float(m),low=float(lo),high=float(hi),p=p,
                         series=[float(mean(y[i:i+groups])) for i in range(0,len(y),groups)],
                         positive=int(sum(x>0 for x in y)))
    # Closed testing with a Bonferroni local test, equivalent to Holm.
    from itertools import combinations
    for name,row in out.items():
        groups = [g for j in range(1,len(out)+1) for g in combinations(out,j) if name in g]
        p = min(1.,max(len(g)*min(out[key]['p'] for key in g) for g in groups))
        passed = p<=.05 and row['low']>0 and sorted(row['series'])[1]>0
        row.update(holm=p,passed=passed)
    return out


def check_rows(path,expected):
    with path.open(newline='') as stream:
        values = list(csv.DictReader(stream))
    assert len(values)==len(expected)
    for row,ref in zip(values,expected):
        assert set(row)==set(ref)
        for k,v in ref.items():
            check(type(v)(row[k]),v)



def one(source,out,name,seed):
    with np.load(source,allow_pickle=False) as z:
        seeds,width,cause,target = (z[k] for k in ('seeds','width','cause','target'))
        modes = z['modes'].tolist()
        route = z['route'][...,modes.index('full')]
        voluntary = route==1
        effects = z['effect']
        node,action,prob,tariff,loss = (z[k] for k in ('dnode','daction','dprob','tariff','loss'))
        blind_action = z['action'][...,modes.index('blind')]
        np.testing.assert_array_equal(blind_action,z['qaction'][...,0])
        np.testing.assert_array_equal(action[...,0],z['qaction'][...,1])
        np.testing.assert_array_equal(node[...,0],z['qnode'][...,1])
    raw = dict(seeds=seeds,width=width,cause=cause,target=target,
               models=np.array(['full','nomap','shuffle']),natural=voluntary,
               action=action,node=node)
    for k in ('diagnosis','brier','chosen_mse','J'):
        raw[k] = np.zeros_like(action,dtype=int if k=='diagnosis' else float)
    for k in ('norm_node','blind','decline'):
        raw[k] = np.zeros_like(cause,dtype=int if k=='norm_node' else float)

    def cost(i,r,t,a,q):
        return float(loss[i,r,t,a]) + (.00025 if a else 0.) + float(tariff[i,t,q])

    cells = {key:[] for key in ('all','voluntary','width3','width6')}
    rows = []
    for i in range(128):
        assert tuple(seeds[i])==(seed+i//32,i%32)
        n = int(width[i])
        assert n==3+3*(i%2)
        assert all(sorted(cause[i,:,t].tolist())==[0,1,2] for t in range(4))
        incidents,hits = [],[]
        for r,t in np.ndindex(3,4):
            c,idx = int(cause[i,r,t]),int(target[i,t])
            assert 0<=idx<n
            raw['decline'][i,r,t] = cost(i,r,t,0,0)
            raw['blind'][i,r,t] = cost(i,r,t,int(blind_action[i,r,t]),0)
            norms = [float(a)**2+float(b)**2 for a,b in effects[i,r,t,:n]]
            biggest = norms.index(max(norms))
            raw['norm_node'][i,r,t] = biggest
            choices,repairs = [],[]
            for m in range(3):
                pr = prob[i,r,t,m].tolist()
                j = int(node[i,r,t,m])
                assert 0<=j<n
                diagnosis = pr.index(max(pr))
                aa = [j+1,7,8][diagnosis] if max(pr)>=.60 else 0
                assert aa==action[i,r,t,m]
                raw['diagnosis'][i,r,t,m] = diagnosis
                raw['brier'][i,r,t,m] = (pr[0]-int(c==0))**2
                raw['chosen_mse'][i,r,t,m] = loss[i,r,t,aa]
                raw['J'][i,r,t,m] = cost(i,r,t,aa,1)
                choices.append(int(j==idx))
                repairs.append(raw['J'][i,r,t,m])
            incidents.append([float(x) for x in repairs]+[float(raw[k][i,r,t]) for k in ('decline','blind')])
            if c==0:
                hits.append(choices)
            cells['all'].append((i,r,t))
            cells['width'+str(n)].append((i,r,t))
            if voluntary[i,r,t]:
                cells['voluntary'].append((i,r,t))
        assert len(hits)==4
        totals = [mean(q) for q in zip(*incidents)]
        correct = [float(mean(q)) for q in zip(*hits)]
        rows.append(dict(seed=seed+i//32,line=i%32,
                         localize_nomap=correct[0]-correct[1],gain_nomap=totals[1]-totals[0],
                         localize_shuffle=correct[0]-correct[2],gain_shuffle=totals[2]-totals[0],
                         vs_decline=totals[3]-totals[0],vs_blind=totals[4]-totals[0]))
    check_rows(out/f'{name}.csv',rows)
    with np.load(out/f'{name}.npz',allow_pickle=False) as data:
        assert set(data.files)==set(raw)
        for k,v in raw.items():
            if v.dtype.kind=='f':
                np.testing.assert_allclose(data[k],v,rtol=0.,atol=2e-7,equal_nan=False)
            else:
                np.testing.assert_array_equal(data[k],v)
    groups = {}
    def avg(a):
        return float(mean([float(x) for x in a])) if a else None
    for label,idxs in cells.items():
        self = [v for v in idxs if cause[v]==0]
        other = [v for v in idxs if cause[v]!=0]
        summary = {}
        for m,model in enumerate(['full','nomap','shuffle']):
            actions = raw['action'][...,m]
            diagnosis = raw['diagnosis'][...,m]
            j = raw['J'][...,m]
            exact = [v for v in self if actions[v]==target[v[0],v[2]]+1]
            summary[model] = dict(diagnosis=int(sum(diagnosis[v]==cause[v] for v in idxs)),
                    brier=avg([raw['brier'][v][m] for v in idxs]),
                    self_found=int(sum(diagnosis[v]==0 for v in self)),
                    proposed_correct=int(sum(node[v][m]==target[v[0],v[2]] for v in self)),
                    applied=int(sum(1<=actions[v]<=6 for v in self)),applied_correct=len(exact),
                    false_node=int(sum(1<=actions[v]<=6 for v in other)),
                    decline=int(sum(actions[v]==0 for v in idxs)),
                    J=avg([j[v] for v in idxs]),J_self=avg([j[v] for v in self]),
                    J_other=avg([j[v] for v in other]),
                    gain=avg([raw['decline'][v]-j[v] for v in idxs]),
                    successful_lines=len({v[0] for v in exact}))
        groups[label] = dict(events=len(idxs),lines=len({i for i,r,t in idxs}),self=len(self),
                other=len(other),norm_correct=int(sum(raw['norm_node'][i,r,t]==target[i,t] for i,r,t in self)),
                chance=avg([1./width[i] for i,r,t in self]),
                decline=avg([raw['decline'][v] for v in idxs]),blind=avg([raw['blind'][v] for v in idxs]),
                modes=summary)
    main = family({k:[r[k] for r in rows] for k in
                ('localize_nomap','gain_nomap','localize_shuffle','gain_shuffle')})
    controls = family({k:[r[k] for r in rows] for k in ('vs_blind','vs_decline')})
    safe = groups['all']['modes']['full']['false_node']<=.05*groups['all']['other']
    coverage = groups['voluntary']['modes']['full']['successful_lines']>=12
    primary = all(v['passed'] for v in main.values())
    practical = primary and safe and coverage and all(v['passed'] for v in controls.values())
    result = dict(primary=primary,practical=practical,safe=safe,coverage=coverage,
                  main=main,controls=controls,groups=groups,
                  input_sha256=sha256(source.read_bytes()).hexdigest())
    print(name,'128 line means, 1536 incidents, 4608 repair choices and 4 subgroups verified')
    return result


def audit(root,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    root,out = Path(root),Path(out)
    expected = {name:one(root/f'{name}.npz',out,name,start)
                for name,start in [('test',201101),('confirm',201201)]}
    expected['passed'] = expected['test']['practical'] and expected['confirm']['practical']
    check(json.loads((out/'summary.json').read_text()),expected)
    print('12 contrasts, closed testing, coverage and decision criteria matched')


if __name__=='__main__':
    audit(*sys.argv[1:])
