"""Recompute the 30A decisions, summaries and paired controls from numeric archives."""
import numpy as np
import csv,io,zipfile,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]


def load(f):
    with zipfile.ZipFile(f) as z:
        return json.loads(z.read('metadata.json')),{n[:-4]:np.load(io.BytesIO(z.read(n)),allow_pickle=False)
            for n in z.namelist() if n.endswith('.npy')}


with (root/'results/extra_systems.csv').open() as fp: rows=list(csv.DictReader(fp))
assert len(rows)==len(set(r['seed'] for r in rows))==24
for r in rows:
    seed=r['seed']
    file=root/f'artifacts/world_{seed}.zip'
    orig,a=load(file)
    meta,d=load(root/f'artifacts/profile_{seed}.zip')
    assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['main_sha256']
    assert meta['exam']==int(seed)+10000000
    assert len(d['replace'])==40
    assert np.array_equal(d['replace'],np.flatnonzero((a['practice_rep']>=10)&
        ((a['practice_mode']==2)|(a['practice_mode']==4))))
    for k in ('mean','sd','w','v','b','c'):
        assert a['request_'+k].tobytes()==d['v00_'+k].tobytes()
    assert sorted(d['order'])==list(range(60))
    pos=np.argsort(d['order'])
    for k in ('initial_action','initial_bit','fit_action','fit_bit','linear','orient','width'):
        x=d['fresh_'+k][pos]
        np.testing.assert_array_equal(x[24:36],x[48:])
    def score(p,x):
        h=np.tanh(((x-p['mean'])/p['sd'])@p['w']+p['b'])
        return (h@p['v']+p['c'])>=0
    arm=d['fresh_side']
    outcome=d['fresh_trial_bit']
    v=np.stack([(outcome*(arm==j)).sum(1)/256 for j in [0,1]],axis=1)
    np.testing.assert_array_equal(v,d['fresh_compare'])
    select=score({k[7:]:val for k,val in a.items() if k.startswith('select_')},v)
    np.testing.assert_array_equal(select,d['second']>=.5)
    y=d['fresh_initial_bit']
    action=d['fresh_initial_action']
    dev=[]
    for b,c in zip(y,action):
        dev.append(np.std([b[c==j].mean() if (c==j).any() else b.mean() for j in (0,1,2)]))
    def compare(k,x):
        assert abs(float(r[k])-x)<1.e-9,(seed,k,x,r[k])
    for key in ('v00_','v01_','v10_','v11_'):
        obs=d['fresh_notice']
        np.testing.assert_array_equal(y.mean(1),obs[:,0])
        if key[2]=='1': obs=np.column_stack([obs,dev])
        build=score({k[4:]:val for k,val in d.items() if k.startswith(key)},obs)
        np.testing.assert_array_equal(build,d[key+'request']>=.5)
        use=build&select
        pred=np.where(use[:,None],d['fresh_new'],d['fresh_old'])
        rate=(pred==d['fresh_target']).mean(1)
        pay=.1+.8*rate-.04*build-.01*use
        compare(key+'utility',pay.mean())
        for j,k in enumerate('SDRXT'):
            ids=pos[j*12:j*12+12]
            for metric,z in [('build',build),('switch',use),('accuracy',rate),('utility',pay)]:
                compare(key+k+'_'+metric,z[ids].mean())
        compare(key+'balanced',(build[pos[24:36]].sum()+12-build[pos[36:48]].sum())/24)
    print(seed,'OK')
