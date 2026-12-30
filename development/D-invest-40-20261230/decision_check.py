"""Recompute the acceptance sets via named operands in the CSV tables."""
from model import *
import json
check()
d={(r['arm'],r['lex'],int(r['seed'])):r for r in rows('diagnostic')}
n={(r['arm'],r['lex'],int(r['seed']),int(r['block'])):r for r in rows('natural')}
verdict=json.loads(Path('results/decision.json').read_text())
for a in LEARN:
    base=a.removesuffix('Cut')
    ok=set(SEEDS);adv=set(SEEDS);full=True;gain=True
    for lex in LEX:
        def diag(label,arm=a):return np.array([float(d[arm,lex,s][label]) for s in SEEDS])
        def nat(label,arm=a):return np.array([[float(n[arm,lex,s,b][label]) for s in SEEDS] for b in BLOCKS])
        tests=[diag(z)-.80 for z in ('Joint','Strong','alpha')]
        tests.extend([diag('Joint')-diag(v)-.30 for v in ('false','mix')])
        tests.append(diag('returnAll')-diag('delete')-.20)
        full &= bool((diag('consistent')==1).all())
        for z in ('AAA','ABB','ABA'):
            tests.extend([nat(z)-.60,nat(z)-nat(z,'Key')+.05])
        more=[diag('Joint')-diag('Joint',base)-.20,nat('ABBchange')-nat('ABBchange',base)-.20]
        for group,collection in [(tests,ok),(more,adv)]:
            for test in group:
                array=np.atleast_2d(test)
                collection.intersection_update([s for s,v in zip(SEEDS,array.mean(0)) if v>0])
                passed=array.mean()>0 and (len(array)==1 or (array.mean(1)>0).sum()>=10)
                if group is tests:full &= bool(passed)
                else:gain &= bool(passed)
    assert sorted(ok)==verdict[a]['intersection']
    assert bool(full and len(ok)>=4)==verdict[a]['both_lexicons_pass']
    if a!=base:
        assert sorted(ok&adv)==verdict[a]['intersection_with_advantage']
        assert bool(full and gain and len(ok&adv)>=4)==verdict[a]['advantage']
    print(a,verdict[a])
