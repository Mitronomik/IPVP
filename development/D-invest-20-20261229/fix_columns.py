"""One-time presentation correction. Use archived plan for original runner and random challenger IDs."""
from world import *
import csv
for name,prefix in [('decisions','plan'),('transfer','history_plan')]:
    p=Path('results')/(name+'.csv')
    rec=rows(name);cache={}
    for r in rec:
        b=r['block'];t=int(r['panel']);j=SEEDS.index(int(r['seed']))
        if b not in cache:cache[b]=read(prefix+b)
        r['runner_candidate_id']=int(cache[b]['runner'][j,t])
        r['random_candidate_id']=int(cache[b]['random'][j,t])
        assert r['runner_candidate_id']!=int(r['leader_id']) or not int(r['available'])
    with p.open('w') as f:
        cols=list(rec[0])
        cols.remove('runner_id');cols.remove('random_id')
        cols.remove('runner_candidate_id');cols.remove('random_candidate_id')
        cols[5:5]=['runner_candidate_id','random_candidate_id']
        for k in ('runner','random'):cols.insert(cols.index(k+'_pay'),k+'_id')
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rec)
