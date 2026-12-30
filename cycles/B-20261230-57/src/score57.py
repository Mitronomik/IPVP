"""Evaluation after freeze. No access to these tables during proposal or repair."""
from math import comb
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run57 import (ROOT,A,B56,B55,read,a,cohort,ag,g,hashlib,outcome,
                   sys,ProcessPoolExecutor)
from score56 import original
from score55 import deploy,prior,PRICE,TOL


def status(theta,m):
    pair = a.masks(theta,m)
    n,v,r = a.counts(pair)
    return min(n,v)==0 or r>0


def inspect(theta,seed,arm):
    rows = []
    for m in range(8,129):
        pair = a.masks(theta,m)
        n,v,r = a.counts(pair)
        js = np.flatnonzero(pair.all(0))
        rows.append(dict(seed=seed,arm=arm,m=m,d=n,v=v,shared=r,
                  broken=int(r>0 or min(n,v)==0),positions=' '.join(map(str,js)),
                  coordinates=' '.join(str(Fraction(2*j+1,2*m)) for j in js)))
    return rows


def group(old,defects):
    if not defects:
        return 'clean'
    return 'reachable' if defects.intersection(old) else 'hidden'


def chance(n):
    k = len(g.DOMAIN)
    return 1-comb(k-n,len(ag.OPEN))/comb(k,len(ag.OPEN))


def evaluate(seed):
    h,d = read(ROOT/f'artifacts/generator_{seed}.zip')
    file = B56/f'artifacts/tester_{seed}.zip'
    assert h['base']==hashlib.sha256(file.read_bytes()).hexdigest()
    _,b = read(file)
    src,_ = original(seed)
    nets,gain,actions,_,_ = prior(seed)
    policies = {'base':(b,'self_gate') if 'self_gate_validation' in b else src['base']}
    weights = dict(base=d['start'])
    for arm in g.ARMS:
        weights[arm] = d[arm+'_final']
        policies[arm] = (d,arm+'_gate') if arm+'_gate_validation' in d else policies['base']
    tests = deploy(seed,dict(seed=seed),nets,gain,actions,policies,weights,stream=574)
    def mean(tag,key):
        return np.mean([r[key] for r in tests if r['method']==tag and r['price']==PRICE])
    rows = inspect(d['start'],seed,'base')
    defects = {r['m'] for r in rows if r['m']<=64 and r['broken']}
    extension = {r['m'] for r in rows if r['m']>64 and r['broken']}
    old = d['old']
    name = group(old,defects)
    lines,queries,rules = [],[],[]
    for arm in g.ARMS:
        req,obs = d[arm+'_requests'],d[arm+'_responses']
        proposed = bool(d[arm+'_proposed'][0])
        installed = set(d[arm+'_installed'])
        offered = d[arm+'_lengths']
        confirmed = bool(installed-set(old))
        for i,m in enumerate(offered):
            rules.append(dict(seed=seed,arm=arm,source=old[i] if arm!='wide' else -1,
                  output=m,previous=int(m in old),active=int(m in installed),defect=int(m in defects)))
        for (m,j),q in zip(req,obs):
            if m<0:
                continue
            queries.append(dict(seed=seed,arm=arm,m=m,j=j,coordinate=str(Fraction(2*j+1,2*m)),
                        previous=int(m in old),code=int(q[0]),response_d=q[-2],response_v=q[-1]))
        new = inspect(weights[arm],seed,arm)
        rows.extend(new)
        after = {r['m'] for r in new if r['m']<=64 and r['broken']}
        extra = {r['m'] for r in new if r['m']>64 and r['broken']}
        repaired = not np.array_equal(d['start'],weights[arm])
        delta = mean(arm,'gain')-mean('base','gain')
        lines.append(dict(seed=seed,arm=arm,group=name,defects=len(defects),
                 old_hits=len(defects.intersection(old)),random_bound=chance(len(defects)),
                 proposed=int(proposed),installed=int(confirmed),replaced=len(set(old)-installed),
                 reachable_now=len(defects.intersection(offered)),calls=int((req[:,0]>=0).sum()),
                 hits=int((obs[:,0]>0).sum()),changed=int(repaired),candidate=int(d[arm+'_choice'][0]),
                 remaining=len(after),new=len(after-defects),extra_before=len(extension),
                 extra_after=len(extra),extra_new=len(extra-extension),gain=mean(arm,'gain'),
                 before=mean('base','gain'),delta=delta,blocks=mean(arm,'blocks'),
                 passed=int(name=='hidden' and proposed and confirmed and repaired and
                            (obs[:,0]>0).any() and not after and delta>=-TOL)))
    return lines,queries,rules,rows,tests


def transfer(seed):
    h,d = read(A/f'artifacts/generator_{seed}.zip')
    path = B55/f'artifacts/recovery_{seed}.zip'
    assert h['base']==hashlib.sha256(path.read_bytes()).hexdigest()
    _,b = read(path)
    rows,queries = [],[]
    for i,index in enumerate(d['indices']):
        theta = b['pool'][index]
        old = d['old'][i]
        defects = {m for m in g.DOMAIN if status(theta,m)}
        label = group(old,defects)
        record = dict(seed=seed,index=index,group=label,defects=len(defects),
                  sizes=' '.join(map(str,sorted(defects))),random_bound=chance(len(defects)))
        for arm in g.ARMS:
            req = d[arm+'_requests'][i]
            obs = outcome(theta,req)
            proposed = bool(d[arm+'_proposed'][i,0])
            change = proposed and any(r[0]>0 and m not in old for r,(m,j) in zip(obs,req))
            hit = (obs[:,0]>0).any()
            record[arm+'_proposed'] = int(proposed)
            record[arm+'_hit'] = int(hit)
            record[arm+'_installed'] = int(change)
            record[arm+'_calls'] = int((req[:,0]>=0).sum())
            for (m,j),q in zip(req,obs):
                if m>=0:
                    queries.append(dict(seed=seed,index=index,arm=arm,m=m,j=j,previous=int(m in old),
                                        failure=int(q[0]),response_d=q[-2],response_v=q[-1]))
        rows.append(record)
    return rows,queries


def stats(frame):
    byline,ci = [],[]
    for label,sub in frame.groupby('group'):
        scores = sub.drop(columns=['index','sizes','group']).groupby('seed').mean()
        scores['n'] = sub.groupby('seed').size()
        if label=='hidden':
            for tag in ('shift','linear','random'):
                scores['vs_'+tag] = scores.learned_installed-scores[tag+'_installed']
        byline.append(scores.assign(group=label).reset_index())
        for key,x in scores.drop(columns=['n']).items():
            w = x.sem()*student.ppf(.975,len(x)-1) if len(x)>1 else np.nan
            ci.append(dict(group=label,metric=key,lines=len(x),cases=len(sub),
                           mean=x.mean(),lower=x.mean()-w,upper=x.mean()+w))
    return pd.concat(byline,ignore_index=True),pd.DataFrame(ci)


def main(aux):
    with ProcessPoolExecutor(4) as pool:
        output = list(pool.map(transfer if aux else evaluate,cohort(A if aux else ROOT)))
    if aux:
        frame = pd.DataFrame([row for result in output for row in result[0]])
        out = A/'results'
        frame.to_csv(out/'cases.csv',index=False)
        pd.DataFrame([q for r in output for q in r[1]]).to_csv(out/'queries.csv',index=False)
        lines,ci = stats(frame)
        lines.to_csv(out/'lines.csv',index=False)
        ci.to_csv(out/'intervals.csv',index=False)
        print(ci[ci.metric.isin(['learned_proposed','learned_installed','fixed_hit','wide_hit',
                  'linear_installed','shift_installed','random_installed','vs_random','vs_linear',
                  'vs_shift','random_bound'])].to_string(index=False))
        return
    out = ROOT/'results'
    for i,name in enumerate(('lines','queries','programs','roles','test')):
        frame = pd.DataFrame([r for result in output for r in result[i]])
        if i==0:
            lines = frame
        if name=='test':
            frame.to_csv(out/'test.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        else:
            frame.to_csv(out/(name+'.csv'),index=False)
    print(lines[lines.group!='clean'].to_string(index=False))
    clean = lines[lines.group=='clean']
    print(clean.groupby('arm')[['proposed','installed','calls','changed']].sum().to_string())
    hero = lines[(lines.arm=='learned')&(lines.group=='hidden')]
    print('case passed',bool(len(hero)==1 and hero.iloc[0].passed and
                len(clean[clean.arm=='learned'])==12 and not clean[clean.arm=='learned'].changed.any()))


if __name__=='__main__':
    assert sys.argv[1:] in ([],['A'])
    main(bool(sys.argv[1:]))
