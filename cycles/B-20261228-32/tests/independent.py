"""Recompute search, deployment, outcomes, predictions and every threshold without importing the project."""
from pathlib import Path
import numpy as np
import csv,io,zipfile,json,hashlib
root=Path(__file__).resolve().parents[1]
eq=np.testing.assert_array_equal
close=lambda x,y:np.testing.assert_allclose(x,y,atol=2e-12,rtol=0.)


def read(file,prefix=''):
    with zipfile.ZipFile(file) as z:
        meta=json.loads(z.read('metadata.json'))
        data={s[len(prefix):-4]:np.load(io.BytesIO(z.read(s)),allow_pickle=False)
              for s in z.namelist() if s.endswith('.npy') and s.startswith(prefix)}
    return meta,data


def gate(data,prefix,x):
    val=lambda k:data[prefix+'_'+k]
    z=(x-val('mean'))/val('sd')
    return (np.tanh(np.dot(z,val('w'))+val('b')).dot(val('v'))+val('c')[0])>=0


def norm(v):
    length=np.linalg.norm(v,axis=-1,keepdims=True)
    return np.where(length>1.e-14,v/np.maximum(length,1.e-14),np.eye(7)[0])


def audit(r):
    meta,data=read(root/'artifacts'/('design_'+r['seed']+'.zip'))
    parent=root.parent/'B-20261228-31/artifacts'/('errors_'+r['parent']+'.zip')
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==meta['parent_sha256']
    info,prior=read(parent,'gate_')
    _,judge=read(root.parent/'B-20261228-30/artifacts'/('world_'+str(info['parent'])+'.zip'),'select_')
    def check(k,v):
        assert abs(float(r[k])-v)<1e-9,(r['seed'],k,v,r[k])
    for phase in ('practice','exam'):
        d={k[len(phase)+1:]:v for k,v in data.items() if k.startswith(phase+'_')}
        n=4 if phase=='practice' else 8
        ids={s:np.flatnonzero(d['mode']==i) for i,s in enumerate('LPIXS')}
        for k,i in ids.items():
            ids[k]=i[np.argsort(d['rep'][i])]
            if k!='P' or n==8: eq(d['rep'][ids[k]],np.arange(n))
        for mode in ('X' if n==4 else 'XP'):
            eq(d['initial'][ids['L']],d['initial'][ids[mode]])
        eq(d['evidence'][ids['L']],d['evidence'][ids['X']])
        eq(d['initial'].mean(1),d['evidence'][:,0])
        eq(
           gate({'a_'+k:v for k,v in prior.items()},'a',d['habit_loss']),d['evidence'][:,1]>=.5)
        eq(d['side'].sum(1),256)
        close(np.linalg.norm(d['route'],axis=-1),1)
        for label in ('habit','designed'):
            avg=np.column_stack([(d[label+'_trial']*(d['side']==k)).sum(1)/256 for k in (0,1)])
            eq(avg,d[label+'_compare'])
            eq(gate({'s_'+k:v for k,v in judge.items()},'s',avg),d[label+'_accept']>=.5)
        if n==4:
            eq(d['pay_side'].sum(1),512)
            diff=(d['pay']*(2*d['pay_side']-1)).sum(1)/512-.04
            close(data['practice_gain'],diff)
    b=gate(data,'gate',d['evidence'])
    masked=d['evidence'].copy()
    masked[:,1]=data['gate_mean'][1]
    eq(gate(data,'gate',masked),d['masked']>=.5)
    eq(b,d['search'])
    take=np.where(b,d['designed_accept'],d['habit_accept'])>=.5
    eq(take,d['adopt'])
    for j in range(len(b)):
        mode='LPIXS'[d['mode'][j]]
        key=[meta['seed'],int(d['rep'][j]),0]
        env=np.random.default_rng(key+[320])
        env.integers(10**8,2**31,size=2)
        w=norm(np.r_[0.,env.normal(size=6)])
        fixed=np.eye(7)[0]
        if mode in 'IS': w=fixed.copy()
        if mode=='X': w=np.zeros(7)
        close(w,d['w'][j])
        coin=env.random(9216)
        hidden=d['hidden'][j]
        assert np.all(abs(hidden)==1)
        rng=np.random.default_rng(key+[321])
        rng.integers(1,2**31,size=3)
        scout=norm(rng.normal(size=(3072,7)))
        random=norm(rng.normal(size=7))
        start=norm(rng.normal(size=7))
        cal=norm(rng.normal(size=(1536,7)))
        eq(rng.permutation(np.arange(512)%2),d['side'][j])
        rng.permutation(np.arange(1024)%2)
        unseen=norm(rng.normal(size=(1024,7)))
        close(start,d['route'][j,0])
        close(random,d['random'][j])
        def prob(v,ix): return .5+.4*hidden[ix]*(v@w)
        def bits(v,ix): return prob(v,ix)>coin[ix]
        eq(bits(fixed,slice(1536)),d['initial'][j])
        eq(bits(scout,slice(1536,4608)),d['scout_bit'][j])
        eq(bits(cal,slice(6144,7680)),d['calibration'][j])
        chosen=d['route'][j,-1] if b[j] else fixed
        close(abs(chosen@w),d['alignment'][j])
        close(abs(random@w),d['random_alignment'][j])
        close(abs(d['shuf_route'][j,-1]@w),d['shuf_alignment'][j])
        close(np.max(np.abs(scout@chosen)),d['nearest'][j])
        for k,v in [('designed',d['route'][j,-1]),('random',random),('permuted',d['shuf_route'][j,-1])]:
            eq(bits(v,slice(4608,6144)),d[k+'_bit'][j])
        end=slice(8192,None)
        for k in ('designed','habit','permuted','random'):
            g=d[k+'_groups'][j]
            q=d[k+'_table'][j]
            unit=norm(q[g[2048:],1:])
            val=prob(unit,end).mean()
            close(val,d[k+'_value'][j])
            p=np.clip(q[g[2048:],0]+np.sum(unseen*q[g[2048:],1:],1),0,1)
            close(((p-prob(unseen,end))**2).mean(),d[k+'_mse'][j])
            if k in ('designed','habit'):
                test=np.where(d['side'][j,:,None],norm(q[g[1536:2048],1:]),fixed)
                eq(bits(test,slice(7680,8192)),d[k+'_trial'][j])
            if k==('designed' if b[j] else 'habit'):
                action=unit if take[j] else fixed
                eq(bits(action,end),d['feedback'][j])
                close(prob(action,end).mean(),d['actual'][j])
        close(prob(fixed,end).mean(),d['baseline'][j])
        pooled=np.column_stack([np.ones(1536),cal])
        coeff=np.linalg.solve(pooled.T@pooled+np.diag([.01]+[3.]*7),pooled.T@d['calibration'][j])
        pooled_p=np.clip(coeff[0]+unseen@coeff[1:],0,1)
        close(((pooled_p-prob(unseen,end))**2).mean(),d['pooled_mse'][j])
    chosen_mse=np.where(take,np.where(b,d['designed_mse'],d['habit_mse']),d['pooled_mse'])
    close(chosen_mse,d['effective_mse'])
    L,P,I,X,S=[ids[k] for k in 'LPIXS']
    lp=np.r_[L,P]
    correct=lambda v:(v[L].sum()+8-v[I].sum())/16
    loss=correct(b)-correct(d['masked']>=.5)
    check('LI_loss',loss)
    diagnose=min(b[L].sum(),b[P].sum())>=6 and max(b[I].sum(),b[S].sum())<=2 and loss>=.25
    synthesis=min(d['alignment'][i].mean() for i in [L,P])>=.75 and (b[lp]&(d['nearest'][lp]<.995)).sum()>=12
    control=True
    for name in ('random','shuf'):
        diff=(d['alignment'][lp]-d[name+'_alignment'][lp]).mean()
        synthesis &= diff>=.3
        check('LP_over_'+('shuffled' if name=='shuf' else name),diff)
    for name in ('random','permuted'):
        diff=(d['designed_value'][lp]-d[name+'_value'][lp]).mean()
        control &= diff>=.08
        check('LP_gain_'+name,diff)
    update=True
    a=d['actual']
    for k,i in ids.items():
        check(k+'_actual',a[i].mean())
        check(k+'_search',b[i].mean())
        check(k+'_adopt',take[i].mean())
        red=1-chosen_mse[i].mean()/d['pooled_mse'][i].mean()
        check(k+'_reduction',red)
        if k in 'LP':
            update &= take[i].sum()>=6 and a[i].mean()>=.78 and (a[i]-d['baseline'][i]).mean()>=.2 and red>=.4
    keep=a[I].mean()>=.8 and a[S].mean()>=.87 and take[X].sum()<=2
    skip=np.where(d['habit_accept']>=.5,d['habit_value'],d['baseline'])
    benefit=(a-skip-.04*b).mean()
    check('all_net_gain',benefit)
    flags=[diagnose,synthesis,update,keep,control and benefit>=.06]
    for k,v in zip(('diagnose','synthesis','update','preserve','controls'),flags): check(k+'_pass',int(v))
    check('pass',int(all(flags)))
    print(r['seed'],*[int(v) for v in flags],int(all(flags)),'OK')


if __name__=='__main__':
    with (root/'results/systems.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==len(set(r['seed'] for r in rows))==24
    for r in rows: audit(r)
