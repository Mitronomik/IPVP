"""Descriptive decomposition only. Keep every archived generation."""
from transfer import *
data=rows('transfer')
out=[]
for b in range(421,433):
    g,w,gap,obs=original(b)
    p=read(f'history_plan{b}');d=read(f'history_test{b}')
    silent=(gap[:,:,0,99]>128)&(gap[:,:,1,99]>128)
    with gzip.open(OLD/f'raw/values{b}.json.gz','rt') as f:raw=json.load(f)['genotypes']
    for t in range(10):
        lead=p['lead'][0,t]
        assert np.all(p['lead'][:,t]==lead)
        val=[Q(*map(int,raw[' '.join(map(str,x))][0])) for x in g[t]]
        z=[r for r in data if int(r['block'])==b and int(r['panel'])==t]
        assert len(z)==5 and all(float(val[int(r['N_id'])])==float(r['N_pay']) for r in z)
        assert not silent[t,lead] or val[lead]==0
        out.append(dict(block=b,generation=t+6,silent_leader=int(silent[t,lead]),leader_J=float(val[lead]),
                    n_positive=sum(x>0 for x in val),best=float(max(val)),silent_candidates=int(silent[t].sum()),
                    selected_silent=int(silent[t,d['N'][:,t]].sum()),losses=sum(float(r['N_pay'])<0 for r in z),
                    positive=sum(float(r['N_pay'])>0 for r in z),duels=sum(int(r['asked']) for r in z),
                    **{a:np.mean([float(r[a+'_net']) for r in z]) for a in POL}))
write('transfer_strata',out)
for status in (0,1):
    z=[r for r in out if r['silent_leader']==status]
    print('silent_leader',status,'panels',len(z),'has_positive',sum(r['best']>0 for r in z))
    for k in ['selected_silent','losses','positive','duels']:print(k,sum(r[k] for r in z))
    for k in POL:print(k,np.mean([r[k] for r in z]))
    print('net advantage',np.mean([r['N']-r['leader'] for r in z]))
