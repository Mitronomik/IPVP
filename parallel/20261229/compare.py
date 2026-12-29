"""Recompute descriptive summaries from three frozen IPVP checkouts (stdlib)."""
from pathlib import Path
from statistics import mean, stdev
import csv, json, math, sys, hashlib

def rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def routing(path):
    data = rows(path/'tasks.csv')
    assert len(data)==2160 and len({(r['series'], r['life'], r['exam_task']) for r in data})==2160
    data=[r for r in data if r['target']=='pair']
    assert len(data)==720
    def describe(q):
        triples=[[float(row[k+'_error']) for k in 'RJS'] for row in q]
        r=mean(t[0] for t in triples)
        g=mean(float(row['gate_error']) for row in q)
        ideal=mean(min(t) for t in triples)
        for t,row in zip(triples,q):
            assert t['RJS'.index(row['route'])]==float(row['gate_error'])
        return dict(n=len(q),R=r,gate=g,strict_gate=sum(int(row['strict']) for row in q),
                    oracle=ideal,oracle_reduction=1-ideal/r,gate_reduction=1-g/r,
                    distinct=sum(max(t)-min(t)>1e-10 for t in triples),
                    opportunity_over_R=sum(t[0]-min(t)>1e-10 for t in triples))
    result={seed:describe([r for r in data if r['series']==seed]) for seed in sorted(set(r['series'] for r in data))}
    return dict(pooled=describe(data),series=result)

def temporal(path):
    data=rows(path/'metrics.csv')
    decisions=rows(path/'decisions.csv')
    assert len(data)==234 and len(decisions)==12
    ans={}
    for policy in ['mlp','gru','ssm','select','react','random','bayes']:
        def m(key,world='shift'):
            a=[float(r[key]) for r in data if r['policy']==policy and r['world']==world]
            assert len(a)==3
            return mean(a)
        a=dict(after=m('post'),first3=m('early'),last4=m('late'),
               stable=m('late','stable'),p3=m('post','period3'),p5=m('post','period5'))
        d=[r for r in decisions if r['network']==policy]
        if d:
            a.update(brier=m('brier'),rhythm=sum(r['rhythm']=='True' for r in d),
                     fast=sum(r['fast']=='True' for r in d))
        ans[policy]=a
    return ans

def depth(path):
    data=rows(path/'scores.csv')
    assert len(data)==52
    def section(mode):
        a=[r for r in data if r['mode']==mode]
        assert len(a)==len(set(r['seed'] for r in a))==13 and all(int(r['n'])==1024 for r in a)
        def delta(name):
            ds=[float(r['net'])-float(r[name]) for r in a]
            diff=mean(ds)
            half=2.178813*stdev(ds)/math.sqrt(13)
            return [diff,diff-half,diff+half]
        def m(k):return mean(float(r[k]) for r in a)
        return dict(n=sum(int(r['n']) for r in a),passed=sum(int(r['pass']) for r in a),
                    before=m('depth_before'),after=m('depth_after'),average=m('avg_depth'),
                    net=m('net'),contrasts={k:delta(k) for k in ['fixed','matched','confidence','lottery','always1','known']})
    return {m:section(m) for m in ['base','new','shift','noise']}

if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:raise SystemExit('python3 compare.py ROUTE_DIR TIME_DIR DEPTH_DIR')
    a,b,c=[Path(s)/'results' for s in sys.argv[1:]]
    paths=[a/'tasks.csv',b/'metrics.csv',b/'decisions.csv',c/'scores.csv']
    result={'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'routing':routing(a),'temporal':temporal(b),'depth':depth(c)}
    print(json.dumps(result,indent=2,allow_nan=False))
