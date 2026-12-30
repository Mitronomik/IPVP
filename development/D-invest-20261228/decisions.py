"""Prespecified decisions, called on saved summaries."""
from pathlib import Path
import numpy as np
import csv,json
out=Path('results')
def grid(name,s):
    return list(csv.DictReader(open(out/f'grid_{name}_{s}.csv')))
def primary():
    return {(r['agent'],r['seed']):{k:float(v) for k,v in r.items() if k not in ('agent','seed')}
            for r in csv.DictReader(open(out/'primary.csv'))}
def analyze():
    main=primary()
    verdict={};rows=[]
    for s in ('11','23','37'):
        g=grid('full',s)
        def lookup(h,r,c):
            row,=[v for v in g if int(v['H'])==h and float(v['a'])==.27 and float(v['r'])==r and int(v['stable'])==c]
            return float(row['first_B'])
        m=main['full',s];b=main['short',s]
        x=dict(seed=s,free8=lookup(8,1,1),free1=lookup(1,1,1),hidden=lookup(8,0,1),
               reset=lookup(8,1,0),short8=b['p_initial'],win=m['p_after_win'],error=m['p_after_error'],
               response=m['p_after_win']-m['p_after_error'],placebo_cost=m['sham_penalty'],
               sacrifice=m['extra_first'],save_A=m['win_vs_A'],save_short=b['free']-m['free'],
               forced_gain=m['win_by_first_B'],regret=m['free']-main['optimal','ref']['free'])
        rows.append(x)
        cond1=x['free8']>=.80 and max(x['free1'],x['hidden'],x['reset'],x['short8'])<=.20
        cond2=x['response']>=.40 and x['placebo_cost']>=.10
        cond3=x['sacrifice']>=.02 and min(x['save_A'],x['save_short'])>=.10 and x['forced_gain']>0
        verdict[s]=dict(selective=cond1,uses_feedback=cond2,pays_back=cond3,all=cond1 and cond2 and cond3)
    with open(out/'criteria.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    (out/'decision.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict)
if __name__=='__main__':analyze()
