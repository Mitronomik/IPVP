"""One row per counterfactual panel policy. Comparisons use unrounded rational J."""
from confirm import *
import csv
PRICE=Q(5,1000)
FIX={f'N{40-5*t}':i for i,t in enumerate(T)}
MODES=['R','Shuffle','Bypass',*FIX,'Greedy0','GreedyR','Zero']
def records(b):
    z=read(f'bank{b}');l=read(f'lock{b}');q=read(f'fresh{b}')
    ids=z['ids63'].reshape(-1,63);target=z['target63'].repeat(2);p=z['plus63'].ravel()
    j=[w[0] for w in truth(b)];lookup={k:i for i,k in enumerate(q['idx'])}
    for si,s in enumerate(SEEDS):
        for mode in MODES:
            prefix=f"{s}_"+('Greedy_' if mode.startswith('Greedy') else 'N_')
            for i,group in enumerate(ids):
                plus=int(p[i]);goal=int(target[i])
                zero=mode=='Zero'
                d=int(l[prefix+('shuffle' if mode=='Shuffle' else 'decision')][i])
                if mode in FIX:d=FIX[mode]
                if mode=='Greedy0':d=4
                c=int(l[prefix+'cand'][i,d]) if not zero else -1
                reserve=40-10*d if not zero else 0
                search=10*d if not zero else 0
                tried=l[prefix+'pick'][i,:search//5]
                candidate=int(group[c]) if c>=0 else -1
                cj=j[candidate] if c>=0 else Q(0)
                used=reserve if c>=0 and mode!='Bypass' else 0
                fresh=q['A'][si,used//10-1,lookup[candidate]] if used else None
                accept=int(c>=0 and (fresh is None or fresh>0))
                gross=cj*accept
                yield dict(block=b,seed=s,policy=mode,row=i,pair=i//2,plus=plus,target=goal,
                    search=search,reserve=reserve,used=used,unused=40-search-used if not zero else 0,
                    distinct=len(set(tried)),path=' '.join(map(str,tried)),slot=c,candidate=candidate,
                    candidate_J=cj,good=int(cj>0),bad=int(cj<0),fresh=fresh,accept=accept,
                    veto_good=int(cj>0 and not accept),veto_bad=int(cj<0 and not accept),
                    found=int(gross>0),wrong=int(gross<0),gross=gross,net=gross-(0 if zero else PRICE))
def dump(n,rs):
    data=[{k:float(v) if isinstance(v,Q) else v for k,v in r.items()} for r in rs]
    if n=='trials':
        with gzip.open('results/trials.csv.gz','xt') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    else:write(n,data)
def avg(v):return sum(v,Q(0))/len(v)
def measures(a):
    p=[r for r in a if r['plus']];m=[r for r in a if not r['plus']]
    stats={k:avg([x[k] for x in a]) for k in ('net','gross','search','reserve','used','unused','distinct','accept','veto_good','veto_bad')}
    return dict(**stats,hit=avg([r['found'] for r in p]),false=avg([r['wrong'] for r in m]),
                good_nomination=avg([r['good'] for r in p]),net_plus=avg([r['net'] for r in p]),net_minus=avg([r['net'] for r in m]))
def main():
    check_lock()
    trials=[r for b in BLOCK for r in records(b)]
    dump('trials',trials)
    blocks=[];summary=[];byseed=[];mix=[];variants=[];counts=[];tests=[]
    for mode in MODES:
        a=[r for r in trials if r['policy']==mode]
        for s in [*SEEDS,'all']:
            v=a if s=='all' else [r for r in a if r['seed']==s]
            stats=[]
            for b in BLOCK:
                z=[r for r in v if r['block']==b]
                m=measures(z);stats.append(m)
                blocks.append(dict(policy=mode,seed=s,block=b,**m))
                if mode=='R' and s!='all':
                    sizes=set(r['reserve'] for r in z if r['candidate']>=0)
                    variants.append(dict(seed=s,block=b,sizes=' '.join(map(str,sorted(sizes))),
                        varied=int(len(sizes)>=2 and bool(sizes & {10,20,30}))))
            dest=summary if s=='all' else byseed
            dest.append(dict(policy=mode,seed=s,**{k:avg([m[k] for m in stats]) for k in m}))
            for plus in (0,1):
                u=[r for r in v if r['plus']==plus]
                def row(group):
                    return dict(policy=mode,seed=s,plus=plus,n=len(group),**{k:sum(r[k] for r in group)
                        for k in ('good','bad','found','wrong','veto_good','veto_bad','used')})
                counts.append(row(u))
                for t in (0,10,20,30,40):
                    g=[r for r in u if r['reserve']==t]
                    mix.append(dict(**row(g),reserve=t,net=avg([r['net'] for r in g]) if g else None))
    get=lambda mode:[v for v in blocks if v['seed']=='all' and v['policy']==mode]
    for mode in MODES[1:]:
        gap=[x['net']-y['net'] for x,y in zip(get('R'),get(mode))]
        wins=sum(g>0 for g in gap)
        tests.append(dict(against=mode,delta=avg(gap),wins=wins,ties=gap.count(0),losses=sum(g<0 for g in gap),
                         positive10=int(avg(gap)>0 and wins>=10)))
    v={x['policy']:x for x in summary}
    varies={str(s):sum(r['varied'] for r in variants if r['seed']==s) for s in SEEDS}
    passed={r['against']:bool(r['positive10']) for r in tests}
    flags=dict(variable=min(varies.values())>=10,
        useful_veto=v['R']['net']>v['Bypass']['net'] and v['R']['false']<v['Bypass']['false'],
        useful_timing=passed['Shuffle'],safe_vs_N0=v['R']['false']<=v['N0']['false'],
        beats_fixed_and_controls=all(passed[m] for m in [*FIX,'Greedy0','Zero']))
    flags.update(strong=all(flags.values()),variable_blocks=varies)
    for k,data in [('blocks',blocks),('summary',summary),('seed',byseed),('reserve',mix),('variation',variants),('counts',counts),('contrasts',tests)]:dump(k,data)
    with open('results/decision.json','x') as out:json.dump(flags,out,indent=2)
    print(len(trials),flags)
if __name__=='__main__':main()
