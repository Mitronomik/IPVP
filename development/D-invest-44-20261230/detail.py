"""Saved-only descriptive extensions. No additional policy runs."""
from core import *
check()
table=[]
for s in SEEDS:
    d=read(f'replayRel{s}_all')
    B=int(d['B'][0]);win=d['rewards']
    for start in [B,1-B]:
        op=d['op'][:,start]
        for target in [B,1-B]:
            good=op==target
            pr=np.where(good[:-1],.95,.55)
            mass=np.where(win,pr,1-pr).prod(0)
            np.testing.assert_allclose(mass.sum(),1,atol=1.e-12,rtol=0.)
            table.append(dict(seed=s,world='B' if target==B else 'A',start='B' if start==B else 'A',
                              retained=mass@good[-3:].all(0),qualifying_rows=good[-3:].all(0).sum(),
                              ever=mass@good[1:].any(0),final=mass@good[-1],
                              **{f'step{t+1}':mass@good[t] for t in range(12)}))
write('exact_rel',table)
res=[];detail=[]
data=rows('matched')
for a in ARMS:
    for s in ['all',*map(str,SEEDS)]:
        pick=[r for r in data if r['arm']==a and (s=='all' or s==r['seed'])]
        for t,target,m in itertools.product(['9','11'],'AB',range(4)):
            rr=[r for r in pick if (r['decision'],r['target'],int(r['m']))==(t,target,m)]
            res.append(dict(arm=a,seed=s,decision=t,target=target,m=m,
                 **{k:np.mean([float(r[k]) for r in rr]) for k in ('right','p_target','posterior_target')}))
    for t in (9,11):
        for m in range(4):
            for factor in ['first','last','target']:
                rr=[r for r in rows('factors') if r['arm']==a and int(r['decision'])==t and int(r['m'])==m and r['factor']==factor]
                detail.append(dict(arm=a,decision=t,m=m,factor=factor,**{k:np.mean([float(r[k]) for r in rr]) for k in ['changed','aligned','reversed','net']}))
write('contrast',res);write('effects',detail)
