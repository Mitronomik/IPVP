"""Post-result explanation of the losses, saved archives only. No reselection."""
from audit import *
ranks=[];archive=[]
witness={(int(v['seed']),int(v['gen'])-1,int(v['row'])) for v in rows('crosses') if v['witness']=='True'}
for s in SEEDS:
    v=read_values(s)
    for a in METHODS:
        z=read(a+str(s))
        pops=[[v[string(x)][0] for x in group] for group in z['genes']]
        finalists=[Q(0)]+[pops[t][z['rank'][t,0]] for t in range(15)]
        picked=finalists[int(z['selected'])]
        top=max(map(max,pops))
        archive.append(dict(key=a+str(s),max_seen=float(top),max_in_cup=float(max(finalists)),
            chosen=float(picked),generation_loss=float(top-max(finalists)),cup_loss=float(max(finalists)-picked)))
        if a!='X':continue
        for t,pop in enumerate(pops):
            for i,j in enumerate(pop):
                if (s,t,i) not in witness:continue
                best=finalists[t+1]
                champ=bool(i==z['rank'][t,0])
                ranks.append(dict(seed=s,gen=t+1,row=i,J=float(j),better_in_generation=sum(y>j for y in pop),
                    tied_others=pop.count(j)-1,champion=champ,champion_J=float(best),above_champ=j>best,
                    tied_champ=j==best,above_selected=j>picked,tied_selected=j==picked,archive_max=j==top))
write('selection_diagnostics',ranks);write('archive',archive)
assert len(ranks)==len(witness)
for q in (ranks,[r for r in ranks if not r['champion']]):
    print(len(q),'events')
    print({k:sum(bool(r[k]) for r in q) for k in ['above_champ','tied_champ','above_selected','tied_selected','archive_max']})
    print('No better candidate in generation',sum(r['better_in_generation']==0 for r in q))
for a in METHODS:
    print(a,[np.mean([r[k] for r in archive if r['key'][0]==a]) for k in ['max_seen','max_in_cup','chosen']])
