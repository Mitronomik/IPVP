"""Cross-check archived probes, bounds and final decisions independently of the learner."""
import csv,hashlib
import numpy as np
from independent import root,eq,close,read,norm,gate

with (root/'results/memory_systems.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(set(r['seed'] for r in rows))==24
for r in rows:
    seed=int(r['seed'])
    m,d=read(root/'artifacts'/f'memory_{seed}.zip')
    primary=root/'artifacts'/f'design_{seed}.zip'
    assert hashlib.sha256(primary.read_bytes()).hexdigest()==m['main_sha256']
    meta,orig=read(primary,'exam_')
    parent=root.parent/'B-20261228-31/artifacts'/('errors_'+r['parent']+'.zip')
    info,_=read(parent,'gate_')
    _,judge=read(root.parent/'B-20261228-30/artifacts'/('world_'+str(info['parent'])+'.zip'),'select_')
    ids=np.flatnonzero(orig['mode']<2)
    assert len(ids)==16
    for key in ('mode','rep'): eq(orig[key][ids],d[key])
    for j,t in enumerate(ids):
        rng=np.random.default_rng([seed,int(d['rep'][j]),0,321])
        rng.integers(1,2**31,size=3)
        scout=norm(rng.normal(size=(3072,7)))
        close(d['probe'][j],scout[d['idx'][j]])
        w=orig['w'][t]
        a=abs(scout@w)
        eq(np.argmax(a),d['upper_idx'][j])
        close(a.max(),d['max_alignment'][j])
        close(a[d['idx'][j]],d['replay_alignment'][j])
        close(abs(orig['route'][t,-1]@w),d['original_alignment'][j])
        side=orig['side'][t]
        scores=np.array([d['trial'][j][side==k].mean() for k in (0,1)])
        close(scores,d['compare'][j])
        take=gate({'s_'+k:v for k,v in judge.items()},'s',scores)
        eq(take,d['accept'][j]>=.5)
        q=d['table'][j][d['groups'][j,2048:]]
        act=norm(q[:,1:]) if take else np.eye(7)[0]
        prob=lambda v:.5+.4*orig['hidden'][t,8192:]*(v@w)
        close(prob(act).mean(),d['replay'][j])
        rng.normal(size=(2,7))
        rng.normal(size=(1536,7))
        rng.permutation(np.arange(512)%2)
        rng.permutation(np.arange(1024)%2)
        u=norm(rng.normal(size=(1024,7)))
        pred=np.clip(q[:,0]+np.sum(q[:,1:]*u,axis=1),0,1)
        close(((pred-prob(u))**2).mean() if take else orig['pooled_mse'][t],d['replay_mse'][j])
    close(orig['actual'][ids],d['original'])
    close(orig['effective_mse'][ids],d['original_mse'])
    for k,i in [('L',d['mode']==0),('P',d['mode']==1),('LP',d['mode']<2)]:
        for name,v in dict(replay=d['replay'],gain=d['original']-d['replay'],
                           reduction=d['replay_mse']-d['original_mse'],
                           beats_upper=d['original_alignment']>d['max_alignment']).items():
            assert abs(float(r[k+'_'+name])-v[i].mean())<1.e-9
    print(seed,len(ids),'OK')
