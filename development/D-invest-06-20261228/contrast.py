"""Descriptive equal-weight summaries. Keep seed rows in summary.csv."""
import csv,collections
agg=collections.defaultdict(list)
for r in csv.DictReader(open('results/summary.csv')):
    if r['old']=='0':agg[r['group'],r['world'],r['policy']].append(r)
with open('results/combined.csv','x') as out:
    w=csv.writer(out)
    cols=list(r)[6:]
    w.writerow(['group','world','policy','n_per_controller',*cols])
    for key,rows in agg.items():
        assert len(rows)==3
        vals=[sum(float(x[k]) for x in rows)/3 for k in cols]
        w.writerow([*key,rows[0]['n'],*vals])
        group,world,pol=key
        if world=='all' and (group=='main' or pol in ('own','simple','balance','reversed_history','keep')) or group in ('main','low') and pol=='own':
            print(*key,*(f'{x:.5f}' for x in vals))
