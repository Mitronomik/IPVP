"""Loop-based verification of D-routing-18, without imports from the experiment."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys
import numpy as np
from scipy.stats import ttest_1samp

LABELS = ['revision','purchase','timing','commit','direct']
MODES = ['full','commit','direct']


def close(x,y):
    if x is None:
        assert y is None
    else:
        assert isclose(float(x),float(y),abs_tol=1e-12,rel_tol=1e-11), (x,y)


def interval(rows,width,probe,selected):
    # Derive the number of full paid updates directly from the ledger.
    assert width in (3,6,9) and selected in (0,1)
    assert width<9 or (not probe and selected==0)
    fee = {3:180000,6:367920,9:0}[width] if probe else 0
    after = width+3*selected
    unit = {3:32400,6:86400,9:162000}[after]
    values = []
    for h,(current,old,mac,steps) in enumerate(rows):
        charges = fee+12000 if h==0 else 0
        assert steps==(810000-charges)//unit and mac==steps*unit+charges
        assert 0<=mac<=810000 and min(current,old)>=0
        values.append((4*current+old)/5 + mac/2_000_000_000)
    return mean(values)


def verify_family(lines,report):
    pvals = {}
    ok = True
    for k,values in zip(LABELS,zip(*lines),strict=True):
        item = report['tests'][k]
        close(mean(values),item['mean'])
        if max(values)==min(values):
            lower = upper = values[0]
            p = float(values[0]==0)
        else:
            result = ttest_1samp(values,0)
            lower,upper = result.confidence_interval()
            p = float(result.pvalue)
        close(lower,item['low'])
        close(upper,item['high'])
        close(p,item['p'])
        pvals[k] = p
        chunks = [mean(values[i:i+32]) for i in range(0,128,32)]
        np.testing.assert_allclose(chunks,item['series'],atol=1e-12,rtol=0.)
    for k,p in pvals.items():
        term = max(q*sum(v>=q for v in pvals.values()) for q in pvals.values() if q<=p)
        item = report['tests'][k]
        close(min(1.,term),item['holm'])
        flag = term<=.05 and item['low']>0 and sum(x>0 for x in item['series'])>=3
        assert item['passed'] == flag
        ok &= flag
    return ok


def review(z, raw, part, first, report):
    values = {k[len(part)+1:]:raw[k] for k in raw.files if k.startswith(part+'_')}
    modes = z['modes'].tolist()
    cols = [modes.index(k) for k in MODES]
    log,ledger = z['log'][:,cols],z['ledger'][:,cols]
    scores,post,panels = z['scores'][:,cols],z['panel_act'],z['panel']
    np.testing.assert_array_equal(values['ids'],z['seeds'])
    np.testing.assert_array_equal(values['post'],post)
    groups = {k:[] for k in report['counts'] if k!='mixed_lines'}
    tp = fp = fn = tn = mixed = tied = 0
    changes = []
    purchases = []
    per_line = []
    for i,ids in enumerate(values['ids']):
        assert tuple(ids)==(first+i//32,i%32)
        life = [[],[],[]]
        for m in range(3):
            n = 3 + 3*(i%2)
            for d in range(4):
                route,act,width,end,pref,probe,ctrl = log[i,m,d,:7]
                assert width==n and end==n+3*act and ctrl==12000
                assert pref==int(scores[i,m,d,1]>scores[i,m,d,0])
                assert route==(0 if n==9 else pref if m==2 else scores[i,m,d].argmax())
                if route!=2:
                    assert act==route and not probe
                else:
                    assert probe=={3:180000,6:367920}[n]
                    assert act==(pref if m==1 else post[i,d])
                life[m].append(interval(ledger[i,m,d],n,route==2,act))
                n = end
        np.testing.assert_allclose(life,values['live'][i],atol=1e-12,rtol=0.)
        local = []
        opportunities = []
        orders = []
        for d in range(4):
            route,action,n,_,a = log[i,0,d,:5].astype(int)
            paid = route==2
            assert values['paid'][i,d]==paid and values['available'][i,d]==(n<9)
            assert values['prior'][i,d]==(a if n<9 else -1)
            table = {}
            for q in (0,1):
                for f in (0,1):
                    block = panels[i,d,q,f]
                    if n==9 and (q or f):
                        assert not block.any()
                        j = 0.
                    else:
                        j = interval(block,n,q,f)
                    close(j,values['panel'][i,d,q,f])
                    table[q,f] = j
            np.testing.assert_array_equal(panels[i,d,int(paid),action],ledger[i,0,d])
            b = int(post[i,d])
            rev = net = v = 0.
            if n==9:
                assert b==-1
                groups['capped'].append(i)
            else:
                assert b in (0,1)
                groups['available'].append(i)
                groups['paid' if paid else 'skip'].append(i)
                v = table[0,a] - table[1,b]
                opportunities.append(v)
                orders.append(int(paid))
                if v==0:
                    tied += 1
                if paid:
                    tp += int(v>0)
                    fp += int(v<=0)
                    net = v
                    purchases.append(net)
                    rev = table[1,a] - table[1,b]
                    if b!=a:
                        changes.append(rev)
                        groups['changed'].append(i)
                        groups['G_to_F' if a else 'F_to_G'].append(i)
                        groups['better' if rev>0 else 'worse' if rev<0 else 'equal'].append(i)
                else:
                    fn += int(v>0)
                    tn += int(v<=0)
            close(v,values['margin'][i,d])
            local.append([rev,net,v,life[1][d]-life[0][d],life[2][d]-life[0][d]])
        mixed += len(set(orders))==2
        for d,row in enumerate(local):
            row[2] = row[1] - (mean(orders)*row[2] if orders else 0.)
        np.testing.assert_allclose(local,values['gain'][i],atol=1e-12,rtol=0.)
        avg = list(map(mean,zip(*local)))
        if orders:
            close(avg[2],(sum(x for x,q in zip(opportunities,orders) if q)
                          - sum(orders)*mean(opportunities))/4)
        per_line.append(avg)
    np.testing.assert_allclose(per_line,values['paired'],atol=1e-12,rtol=0.)
    for k,ids in groups.items():
        assert report['counts'][k]==dict(lines=len(set(ids)),events=len(ids))
    assert mixed==report['counts']['mixed_lines']
    for col,name in enumerate(MODES):
        close(values['live'][:,col].mean(), report['J'][name])
    def ratio(a,b):
        return a/b if b else None
    for k,v in dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=ratio(tp,tp+fp),
                    recall=ratio(tp,tp+fn),accuracy=ratio(tp+tn,tp+fp+fn+tn),
                    equal=tied,revision_share=ratio(len(changes),len(purchases)),
                    mean_changed=mean(changes) if changes else None,
                    mean_paid=mean(purchases) if purchases else None,
                    mean_held=mean(row[1]-row[0] for row in per_line)).items():
        close(v,report['decisions'][k])
    coverage = mixed>=12 and all(len(set(groups[k]))>=12 for k in ('changed','paid','skip'))
    assert coverage==report['coverage']
    family = verify_family(per_line,report)
    assert (coverage and family)==report['passed']
    print(part,'128 lineages, 512 full decisions, panel costs, timing, 5 paired tests and coverage OK')


def audit(root,out):
    summary = json.loads((out/'summary.json').read_text())
    assert summary['modes']==MODES and summary['contrasts']==LABELS
    with np.load(out/'paired.npz',allow_pickle=False) as raw:
        for part,first in [('test',181101),('confirm',181201)]:
            p = root/(part+'.npz')
            assert summary['inputs'][p.name]==sha256(p.read_bytes()).hexdigest()
            with np.load(p,allow_pickle=False) as z:
                review(z,raw,part,first,summary[part])
    assert summary['passed']==(summary['test']['passed'] and summary['confirm']['passed'])
    print('Independent D-routing-18 checks passed, scientific criterion',summary['passed'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit18.py LIFE_RESULTS OWN_RESULTS')
    audit(*map(Path,sys.argv[1:]))
