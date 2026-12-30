"""Loop-based verification of D-routing-19, without experiment imports."""
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean,pstdev
import sys
import numpy as np
from scipy.stats import ttest_1samp

LABELS = ['purchase','against_F','revision','carry','timing','direct','commit','charged','fixed','forecast']
MODES = ['full','direct','commit','charged','fixed']


def close(x,y):
    if x is None:
        assert y is None
    else:
        assert isclose(float(x),float(y),abs_tol=1e-12,rel_tol=1e-10), (x,y)


def interval(rows,width,probe,selected,reserve=12000):
    assert width in (3,6,9) and selected in (0,1)
    assert width<9 or (not probe and selected==0)
    cost0 = reserve
    if probe:
        u,v = width*(width+6),(width+3)*(width+9)
        cost0 += 1360*(u+v)+240*u+480*(3 if width==3 else 2)*u
    unit = {3:32400,6:86400,9:162000}[width+3*selected]
    values = []
    for h,(current,old,mac,steps) in enumerate(rows):
        extra = 0 if h else cost0
        assert steps==(810000-extra)//unit and mac==steps*unit+extra
        assert 0<=mac<=810000 and min(current,old)>=0
        values.append((4*current+old)/5 + mac/2_000_000_000)
    return mean(values)


def verify_family(lines,report,labels):
    pvals = {}
    ok = True
    for k,values in zip(labels,zip(*lines),strict=True):
        item = report[k]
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
        item = report[k]
        close(min(1.,term),item['holm'])
        flag = term<=.05 and item['low']>0 and sum(x>0 for x in item['series'])>=3
        assert item['passed'] == flag
        ok &= flag
    return ok


def counted(lines):
    return {'events':len(lines),'lines':len(set(lines))}


def avg(values):
    return mean(values) if values else None


def verify_aux(choices,report):
    """Check all eligible decisions, including skipped probes."""
    for name in ['all','F','G']:
        rows = [r for r in choices if name=='all' or 'FG'[r['a']]==name]
        for col in ['direct','F','both']:
            obs = [(r['paid'],r[col]) for r in rows]
            entry = report['buy'][name][col]
            for k,paid,good in [('tp',True,True),('fp',True,False),('fn',False,True),('tn',False,False)]:
                assert sum(p==paid and (v>0)==good for p,v in obs)==entry[k]
            close(avg([v for p,v in obs if p]),entry['paid_mean'])
            close(avg([v for p,v in obs if not p]),entry['missed_mean'])
            close(avg([v for p,v in obs]),entry['all_mean'])
            close(avg([int(v>0) for p,v in obs if p]),entry['precision'])
            close(avg([int(p) for p,v in obs if v>0]),entry['recall'])
            close(avg([int((v>0)==p) for p,v in obs]),entry['accuracy'])
    for n in ('all','3','6'):
        rows = [r for r in choices if n=='all' or str(r['width'])==n]
        info = report['calibration'][n]
        yes = [r for r in rows if r['z']>0]
        reverse = [r for r in rows if r['z']<=0<r['m']]
        for group,key in [(rows,'total'),(yes,'positive'),(reverse,'reversed')]:
            assert counted([r['i'] for r in group])==info[key]
        for key,col in [('observed','F'),('forecast','m'),('spread','sd')]:
            close(avg([r[col] for r in rows]),info[key])
        errors = [r['m']-r['F'] for r in rows]
        close(avg(errors),info['error'])
        close(sqrt(mean(x*x for x in errors)) if rows else None,info['rmse'])
        close(avg([int(r['F']>0) for r in yes]),info['precision'])
        close(avg([r['F'] for r in reverse]),info['mean_reversed'])
    info = report['calibration']['penalty']
    moved = [r for r in choices if r['moved']]
    assert counted([r['i'] for r in moved])==info['changed']
    close(avg([r['penalty'] for r in moved]),info['conditional'])
    close(sum(r['penalty'] for r in choices)/512,info['gain'])


def review(z,raw,part,first,report):
    v = {k[len(part)+1:]:raw[k] for k in raw.files if k.startswith(part+'_')}
    cols = [z['modes'].tolist().index(k) for k in MODES]
    variant = z['variants'].tolist().index('full')
    log,ledger = z['log'][:,cols],z['ledger'][:,cols]
    pred,scores = z['predictions'][:,:,variant],z['scores'][:,:,variant]
    post,panels,reset = z['panel_act'],z['panel'],z['reset']
    for src,k in [(post,'post'),(z['seeds'],'ids'),(pred,'predictions'),(scores,'scores')]:
        np.testing.assert_array_equal(src,v[k])
    groups = {k:[] for k in report['counts'] if k!='mixed_lines'}
    mixed = 0
    observations,by_line = [],[]
    changes,inherited = [],[]
    for i,ids in enumerate(v['ids']):
        assert tuple(ids)==(first+i//32,i%32)
        life = [[] for _ in MODES]
        for j in range(len(MODES)):
            n = 3+3*(i%2)
            for d in range(4):
                route,act,width,end,pref,probe,ctrl = log[i,j,d,:7]
                assert width==n and end==n+3*act and ctrl==(0 if j==4 else 12000)
                if route!=2:
                    assert act==route and not probe
                else:
                    assert probe=={3:180000,6:367920}[n]
                    assert act==(pref if j==2 else post[i,d])
                if j==1:
                    assert route==pref
                if j>=3:
                    assert route==0
                life[j].append(interval(ledger[i,j,d],n,route==2,act,ctrl))
                n = end
        np.testing.assert_allclose(life,v['live'][i],atol=1e-12,rtol=0.)
        local = []
        offered = []
        orders = []
        for d in range(4):
            route,action,n,_,a = map(int,log[i,0,d,:5])
            paid = route==2
            assert v['paid'][i,d]==paid and v['available'][i,d]==(n<9)
            assert v['prior'][i,d]==(a if n<9 else -1) and v['width'][i,d]==n
            np.testing.assert_array_equal(panels[i,d,int(paid),action],ledger[i,0,d])
            table = {}
            for q in range(3):
                for f in (0,1):
                    block = panels[i,d,q,f] if q<2 else reset[i,d,f]
                    if n==9 and (q or f):
                        assert not block.any()
                        j = 0.
                    else:
                        j = interval(block,n,q>0,f)
                    close(j,v['panel'][i,d,q,f] if q<2 else v['reset'][i,d,f])
                    table[q,f] = j
            raw = [0.]
            robust = [0.]
            for c in (0,1):
                estimates = list(map(float,pred[i,d,:,c]))
                sd = pstdev(estimates)
                raw.append(mean(estimates))
                robust.append(raw[-1]-.5*sd)
            np.testing.assert_allclose(robust,scores[i,d],atol=1.e-10,rtol=1.e-6)
            assert route==(0 if n==9 else robust.index(max(robust)))
            assert a==int(n<9 and robust[1]>0)
            raw_route = 0 if n==9 else raw.index(max(raw))
            assert raw_route==v['raw'][i,d]
            b = int(post[i,d])
            primary = secondary = rev = carry = term = penalty = price = held = 0.
            if n==9:
                assert b==-1
                groups['capped'].append(i)
            else:
                assert b in (0,1)
                groups['available'].append(i)
                groups['paid' if paid else 'skip'].append(i)
                primary = table[0,a]-table[1,b]
                secondary = table[0,0]-table[1,b]
                rev = table[1,a]-table[1,b]
                carry = table[2,b]-table[1,b]
                penalty = (table[1,b] if raw_route==2 else table[0,raw_route])-life[0][d]
                term = raw[2]*(2*secondary-raw[2])
                observations.append(dict(i=i,width=n,a=a,paid=paid,direct=primary,F=secondary,
                                         both=min(primary,secondary),m=raw[2],sd=sd,z=robust[2],
                                         penalty=penalty,moved=raw_route!=route))
                offered.append(primary)
                orders.append(int(paid))
                if paid:
                    price = table[0,a]-table[2,a]
                    held = table[2,a]-table[1,a]
                    close(primary,price+held+rev)
                    inherited.append(carry)
                    if b!=a:
                        changes.append(rev)
                        groups['changed'].append(i)
                        groups['G_to_F' if a else 'F_to_G'].append(i)
                        groups['better' if rev>0 else 'worse' if rev<0 else 'equal'].append(i)
            for k,x in dict(value=primary,value_F=secondary,revision=rev,carry=carry,
                            price=price,held=held,penalty=penalty).items():
                close(x,v[k][i,d])
            local.append([primary*paid,secondary*paid,rev*paid,carry*paid,primary,
                          *(r[d]-life[0][d] for r in life[1:]),term])
        mixed += len(set(orders))==2
        for row in local:
            row[4] = row[0]-(mean(orders)*row[4] if orders else 0.)
        np.testing.assert_allclose(local,v['gain'][i],atol=1e-12,rtol=0.)
        line = list(map(mean,zip(*local)))
        if orders:
            close(line[4],(sum(x for x,q in zip(offered,orders) if q)-sum(orders)*mean(offered))/4)
        by_line.append(line)
    np.testing.assert_allclose(by_line,v['paired'],atol=1e-12,rtol=0.)
    for k,ids in groups.items():
        assert report['counts'][k]==counted(ids)
    assert mixed==report['counts']['mixed_lines']
    for j,k in enumerate(MODES):
        close(v['live'][:,j].mean(),report['J'][k])
    verify_aux(observations,report)
    for k,x in dict(price=v['price'].mean(),held_inheritance=v['held'].mean(),
                    revision=v['paired'][:,2].mean(),reserve=report['J']['charged']-report['J']['fixed'],
                    average_revision_if_changed=avg(changes),average_carry_if_paid=avg(inherited)).items():
        close(x,report['composition'][k])
    coverage = mixed>=12 and all(len(set(groups[k]))>=12 for k in ('changed','paid','skip'))
    assert coverage==report['coverage']
    one = verify_family([r[:5] for r in by_line],report['main'],LABELS[:5])
    two = verify_family([r[5:] for r in by_line],report['controls'],LABELS[5:])
    assert (coverage and one)==report['primary'] and (coverage and one and two)==report['practical']
    print(part,'128 lineages, 512 full decisions, panel/reset, timing, ensemble, 10 paired tests OK')


def audit(root,out):
    summary = json.loads((out/'summary.json').read_text())
    assert summary['modes']==MODES and summary['contrasts']==LABELS
    with np.load(out/'paired.npz',allow_pickle=False) as raw:
        for part,first in [('test',191101),('confirm',191201)]:
            p = root/(part+'.npz')
            assert summary['inputs'][p.name]==sha256(p.read_bytes()).hexdigest()
            with np.load(p,allow_pickle=False) as z:
                review(z,raw,part,first,summary[part])
    for key in ('primary','practical'):
        assert summary[key]==(summary['test'][key] and summary['confirm'][key])
    assert summary['passed']==summary['practical']
    print('Independent D-routing-19 checks passed, scientific criterion',summary['passed'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit19.py LIFE_RESULTS OWN_RESULTS')
    audit(*map(Path,sys.argv[1:]))
