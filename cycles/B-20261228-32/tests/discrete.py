"""Audit the three-command transfer without importing the simulator or the learner."""
import numpy as np
import csv,hashlib
from independent import read,root,eq,close,gate


def audit(row):
    seed=row['seed']
    meta,d=read(root/f'artifacts/discrete_{seed}.zip')
    primary=root/f'artifacts/design_{seed}.zip'
    assert hashlib.sha256(primary.read_bytes()).hexdigest()==meta['main_sha256']
    info,p=read(primary,'gate_')
    prev,z=read(root.parent/'B-20261228-31/artifacts'/('errors_'+str(info['parent'])+'.zip'),'gate_')
    _,q=read(root.parent/'B-20261228-30/artifacts'/('world_'+str(prev['parent'])+'.zip'),'select_')
    def decision(m,x): return gate({'v_'+k:y for k,y in m.items()},'v',x)
    eq(np.sort(d['order']),np.arange(24))
    mode=d['order']//6
    expected=(d['old']+2*d['condition']-1)%3
    expected[mode==3]=d['old'][mode==3]
    eq(d['truth'],expected)
    goal=expected[:,8192:]
    def response(a,j): return (a==expected[:,j:j+a.shape[1]])^d['flip'][:,j:j+a.shape[1]].astype(bool)
    eq(d['initial'],response(d['old'][:,:1536],0))
    eq(d['scout_bit'],response((d['old'][:,1536:4608]+d['scout'])%3,1536))
    eq(d['bit'],response(d['cal'],6144))
    eq(d['feedback'],response(d['executed'],8192))
    eq(d['evidence'][:,0],d['initial'].mean(1))
    eq(d['evidence'][:,1]>=.5,decision(z,d['habit_loss']))
    search=decision(p,d['evidence'])
    eq(search,d['search'])
    eq(d['variation'].argmax(1),d['design'])
    eq(d['side'].sum(1),256)
    for k,j in [('designed',d['design']),('chance',d['random']),('neighbor',np.ones(24,dtype=int))]:
        eq(d[k+'_bit'],response((d['old'][:,4608:6144]+j[:,None])%3,4608))
    for k in ('habit','designed','chance','neighbor','pooled'):
        group=d[k+'_groups']
        hold=np.arange(24)[:,None]
        pred=d[k+'_table'][hold,group,d['old'][:,6144:]]
        cand=pred.argmax(2)
        eq(d[k+'_candidate'],cand[:,2048:])
        trial=np.where(d['side'],cand[:,1536:2048],d['old'][:,7680:8192])
        eq(d[k+'_trial'],response(trial,7680))
        pair=np.column_stack([(d[k+'_trial']*(d['side']==j)).sum(1)/256 for j in (0,1)])
        eq(pair,d[k+'_compare'])
        choose=decision(q,pair)
        eq(choose,d[k+'_accept']>=.5)
        eq(np.where(choose[:,None],cand[:,2048:],d['old'][:,8192:]),d[k+'_action'])
        truth=.1+.8*np.eye(3)[goal]
        truth[mode==2]=.5-.4*np.eye(3)[d['old'][mode==2,8192:]]
        close(((pred[:,2048:]-truth)**2).mean((1,2)),d[k+'_error'])
        for i,m in enumerate('LPXS'):
            assert abs(float(row[m+'_'+k])-(d[k+'_action'][mode==i]==goal[mode==i]).mean())<1.e-9
    eq(np.where(search[:,None],d['designed_action'],d['habit_action']),d['executed'])
    for i,m in enumerate('LPXS'):
        mask=mode==i
        for label,v in [('actual',(d['executed']==goal).mean(1)),('search',search),('other',search&(d['design']!=0))]:
            assert abs(float(row[m+'_'+label])-v[mask].mean())<1.e-9
    print(seed,24,'discrete episodes OK')


with (root/'results/discrete_systems.csv').open() as f: rows=list(csv.DictReader(f))
assert len(rows)==len(set(r['seed'] for r in rows))==24
for r in rows: audit(r)
