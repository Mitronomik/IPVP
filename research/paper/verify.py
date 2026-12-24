"""Cross-check saved CSVs with integer state weights and independently grouped suffixes."""
from pathlib import Path
import math, csv, sys
from collections import defaultdict
from statistics import median
import numpy as np

if not __debug__: raise RuntimeError('Run without -O')
root=Path(__file__).resolve().parent
paper=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'paper-01-20261222'
data=paper/'evidence'/'data'
def records(path):
    with open(path, newline='') as f: return list(csv.DictReader(f))

def q_int(bits):
    # Unnormalized likelihoods, common denominator 16*8 per step cancels.
    a=b=1
    for bit in bits:
        a,b=(15*a+b)*(5 if bit==0 else 3),(a+15*b)*(3 if bit==0 else 5)
    return ((15*a+b)*3+(a+15*b)*5)/(128*(a+b))

def check(u,v):
    assert abs(float(u)-float(v))<=2e-13,(u,v)

obs=np.load(data/'y.npy',allow_pickle=False).tolist()
truth=list(map(q_int,obs))
for u,v in zip(truth,np.load(data/'pstar.npy',allow_pickle=False),strict=True):check(u,v)
j={(row['seed'],arm):float(row['J'+arm]) for row in records(data/'g_estimates.csv') for arm in ['00','01','10','11']}
assert len(j)==20
rows=records(root/'windows.csv')
lines=records(root/'comparisons.csv')
assert len(lines)==120 and [int(r['k']) for r in rows]==[1,2,4,8,16,48]
for row in rows:
    k=int(row['k'])
    groups=defaultdict(list)
    filt=[]
    for history,t in zip(obs,truth,strict=True):
        groups[bytes(history[-k:])].append(t)
        filt.append(abs(q_int(history[-k:])-t))
    baseline=math.fsum(abs(median(g)-v) for g in groups.values() for v in g)/len(obs)
    bayes=math.fsum(filt)/len(obs)
    check(row['empirical_min_mae'],baseline)
    check(row['filter_mae'],bayes)
    assert len(groups)==int(row['groups']) and sum(len(g)==1 for g in groups.values())==int(row['singletons'])
    selected=[r for r in lines if int(r['k'])==k]
    assert len(selected)==20 and set(j)=={(r['seed'],r['arm']) for r in selected}
    for r in selected:
        actual=j[r['seed'],r['arm']]
        check(r['J'],actual)
        check(r['min_minus_J'],baseline-actual)
        check(r['filter_minus_J'],bayes-actual)
    wins=[sum(baseline-v>2e-13 for (s,m),v in j.items() if m==a) for a in ('00','10','01','11')]
    assert sum(wins)==int(row['gru_beats_min'])
    assert sum(bayes-v>2e-13 for v in j.values())==int(row['gru_beats_filter'])
    print(k,wins)
print('Verified 120 comparisons')
