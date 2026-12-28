"""Recompute paired-stream properties, decisions and criteria without importing experiment code."""
from pathlib import Path
import numpy as np
import csv,io,zipfile,json,hashlib
root=Path(__file__).resolve().parents[1]
with (root/'results/systems.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(set(r['seed'] for r in rows))==24
eq=np.testing.assert_array_equal


def load(file,prefix=''):
    with zipfile.ZipFile(file) as z:
        meta=json.loads(z.read('metadata.json'))
        data={s[:-4]:np.load(io.BytesIO(z.read(s)),allow_pickle=False)
              for s in z.namelist() if s.endswith('.npy') and s.startswith(prefix)}
    return meta,data


def gate(data,prefix,x):
    val=lambda k:data[prefix+'_'+k]
    z=(x-val('mean'))/val('sd')
    return (np.tanh(np.dot(z,val('w'))+val('b')).dot(val('v'))+val('c')[0])>=0


def frequencies(ids,y,n):
    count=np.bincount(ids,minlength=n)
    return (np.bincount(ids[y==1],minlength=n)+1)/(count+2)


def audit(r):
    meta,data=load(root/'artifacts'/('errors_'+r['seed']+'.zip'))
    parent=root.parent/'B-20261228-30/artifacts'/('world_'+r['parent']+'.zip')
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==meta['parent_sha256']
    _,prior=load(parent,'select_')
    def check(k,v):
        assert abs(float(r[k])-v)<1e-9,(r['seed'],k,v,r[k])
    mistakes=[]
    for phase in ('practice','exam'):
        d={k[len(phase)+1:]:v for k,v in data.items() if k.startswith(phase+'_')}
        n=8 if phase=='practice' else 10
        idx={s:np.flatnonzero(d['mode']==i) for i,s in enumerate('LPXTS')}
        for k,i in idx.items():
            idx[k]=i[np.argsort(d['rep'][i])]
            if k!='P' or n==10: eq(d['rep'][idx[k]],np.arange(n))
        for mode in ('XT' if n==8 else 'XTP'):
            for k in ('old','initial','flip','past','probe','shift','rotation'):
                eq(d[k][idx['L']],d[k][idx[mode]])
            eq(d['condition'][idx['L'],:3072],d['condition'][idx[mode],:3072])
        for k in ('group','w','v','c','b','loss','model','bit'):
            eq(d[k][idx['L']],d[k][idx['T']])
        eq(d['condition'][idx['T'],3072:],0)
        eq(d['condition'][idx['S']],0)
        # Reconstruct the physical condition independently of the fallible policy.
        number=8 if phase=='practice' else 10
        phys=[]
        for j in range(number):
            seed=np.random.SeedSequence([meta['seed'],j,int(phase=='practice'),31]).spawn(1)[0]
            phys.append(2-np.random.default_rng(seed).integers(3,size=4608))
        baseline=np.stack(phys)[d['rep']]
        eq((baseline+d['shift'][:,None]*d['condition'])%3,d['truth'])
        mistakes.append(int(np.count_nonzero(baseline[idx['L']]!=d['old'][idx['L']])))
        def response(a,start):
            end=start+a.shape[1]
            return (a==d['truth'][:,start:end])^d['flip'][:,start:end].astype(bool)
        eq(response(d['old'][:,:1536],0),d['initial'])
        eq(response(d['probe'],1536),d['bit'])
        eq(response(d['tested'],3072),d['result'])
        eq(d['side'].sum(1),256)
        compare=np.column_stack([(d['result']*(d['side']==k)).sum(1)/256 for k in (0,1)])
        eq(compare,d['compare'])
        eq(gate(prior,'select',compare),d['select']>=.5)
        for j in range(len(d['rep'])):
            a,g=d['old'][j],d['group'][j]
            y=d['initial'][j]
            for k,h,size in [('past',a,3),('rates',g,4)]:
                rates=frequencies(h[:1024],y[:1024],size)
                eq(d[k][j],rates)
                loss=((rates[h[1024:1536]]-y[1024:])**2).mean()
                assert abs(d['loss'][j,int(k=='rates')]-loss)<1e-12
            key=np.ravel_multi_index((g[1536:3072],a[1536:3072],d['probe'][j]),(4,3,3))
            table=frequencies(key,d['bit'][j],36).reshape(4,3,3)
            eq(d['model'][j],table)
            alt=table[g,a].argmax(1)
            eq(d['alternative'][j],alt[3584:])
            eq(d['tested'][j],np.where(d['side'][j],alt[3072:3584],a[3072:3584]))
        if n==8:
            eq(response(d['pay_action'],3584),d['pay_bit'])
            eq(d['pay_side'].sum(1),512)
            diff=(d['pay_bit']*(2*d['pay_side']-1)).sum(1)/512-.01
            np.testing.assert_allclose(data['advantage'],diff*d['select']-.04,atol=1.e-14)
    b=gate(data,'gate',d['loss'])
    masked=gate(data,'gate',d['loss'][:,[0,0]])
    take=b&gate(prior,'select',compare)
    reverse=b&gate(prior,'select',compare[:,::-1])
    eq(b,d['build'])
    eq(masked,d['masked']>=.5)
    eq(take,d['switch'])
    eq(reverse,b&(d['swapped']>=.5))
    eq(d['executed'],np.where(take[:,None],d['alternative'],d['old'][:,3584:]))
    eq(response(d['executed'],3584),d['feedback'])
    truth=d['truth'][:,3584:]
    def rate(a): return (a==truth).mean(1)
    old=rate(d['old'][:,3584:])
    new=rate(d['alternative'])
    live=rate(d['executed'])
    g=d['group'][:,3584:]
    problematic=np.take_along_axis(d['rates'],g,axis=1)<.5
    match=(problematic==d['condition'][:,3584:]).mean(1)
    # Verify all 3 alternative outcome probabilities on the structured cases.
    for k in 'LP':
        for j in idx[k]:
            tab=d['model'][j][g[j],d['old'][j,3584:]]
            expected=.1+.8*np.eye(3)[truth[j]]
            assert abs(np.mean((tab-expected)**2)-d['new_mse'][j])<1e-12
    drop=(d['previous_mse']-d['new_mse'])*take
    for k,i in idx.items():
        for key,z in [('actual',live),('proposed',new),('build',b),('switch',take),
                      ('class_accuracy',match),('old',old),('drop',drop)]:
            check(k+'_'+key,z[i].mean())
    notice=all(b[idx[k]].sum()>=8 for k in 'LPT') and all(b[idx[k]].sum()<=2 for k in 'XS')
    choose=all(take[idx[k]].sum()>=8 for k in 'LP') and all(take[idx[k]].sum()<=1 for k in 'XST')
    quality=True
    control=True
    for k,cut in [('L',.85),('P',.75)]:
        i=idx[k]
        quality &= match[i].mean()>=cut and (d['loss'][i,0]-d['loss'][i,1]).mean()>=.05
        control &= live[i].mean()>=cut and (live[i]-old[i]).mean()>=.2 and drop[i].mean()>=.04
    control &= all(live[idx[k]].mean()>=.98 for k in 'ST')
    pair=np.r_[idx['L'],idx['P']]
    lt=np.r_[idx['L'],idx['T']]
    effect=(live-np.where(reverse,new,old))[lt].mean()
    required=np.r_[pair,idx['X']]
    want=np.arange(30)<20
    mask=(b[required]==want).mean()-(masked[required]==want).mean()
    check('LT_swap',effect)
    check('LPX_mask',mask)
    controls=effect>=.2 and mask>=.15
    for key in ('pooled','shuffled','broken','direct'):
        diff=(new-rate(d[key+'_action']))[pair].mean()
        check('LP_'+key+'_gain',diff)
        if key!='direct': controls &= diff>=.20
    net=.8*(live-old).mean()-.04*b.mean()-.01*take.mean()
    check('all_utility_gain',net)
    flags=[notice,choose,quality,control,controls,net>=.04]
    for k,v in zip(('build','choice','class','model','ablation','utility'),flags): check(k+'_pass',int(v))
    check('pass',int(all(flags)))
    print(r['seed'],*[int(v) for v in flags],int(all(flags)),*mistakes,'OK')


for r in rows: audit(r)
