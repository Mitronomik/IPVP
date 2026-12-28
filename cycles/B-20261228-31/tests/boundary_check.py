"""Audit 31A pairs, target construction and decisions from archives, without experiment imports."""
from pathlib import Path
import numpy as np
import csv,io,zipfile,json,hashlib
root=Path(__file__).resolve().parents[1]
eq=np.testing.assert_array_equal
with (root/'results/boundary_systems.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(set(r['seed'] for r in rows))==24


def read(file,prefix=''):
    with zipfile.ZipFile(file) as z:
        meta=json.loads(z.read('metadata.json'))
        data={s[len(prefix):-4]:np.load(io.BytesIO(z.read(s)),allow_pickle=False)
              for s in z.namelist() if s.endswith('.npy') and s.startswith(prefix)}
    return meta,data


def decision(p,x):
    return np.tanh((x-p['mean'])/p['sd']@p['w']+p['b'])@p['v']+p['c'][0]>=0


for row in rows:
    seed=row['seed']
    meta,d=read(root/f'artifacts/boundary_{seed}.zip')
    primary=root/f'artifacts/errors_{seed}.zip'
    assert hashlib.sha256(primary.read_bytes()).hexdigest()==meta['main_sha256']
    _,first=read(primary,'gate_')
    _,second=read(root.parent/'B-20261228-30/artifacts'/('world_'+row['parent']+'.zip'),'select_')
    eq(np.sort(d['order']),np.arange(24))
    for k in ('old','truth','condition','probe','bit','side','flip','pooled','oracle'):
        eq(d[k][::2],d[k][1::2])
    eq((d['old']+2*d['condition']-1)%3,d['truth'])
    assert not (d['truth']==d['old']).any()
    eq(d['initial'][::2],d['flip'][::2,:1536])
    eq(d['initial'][1::2],d['condition'][1::2,:1536]^d['flip'][1::2,:1536])
    eq(d['bit'],(d['probe']==d['truth'][:,1536:3072])^d['flip'][:,1536:3072].astype(bool))
    eq(d['result'],(d['tested']==d['truth'][:,3072:3584])^d['flip'][:,3072:3584].astype(bool))
    eq(d['side'].sum(1),256)
    compare=np.column_stack([(d['result']*(d['side']==k)).sum(1)/256 for k in [0,1]])
    eq(compare,d['compare'])
    for j in range(48):
        for k,ids in enumerate(((d['old'][j]+j%2)%3,d['group'][j])):
            bits=d['initial'][j]
            v=np.zeros(4)
            for i in range(4):
                sel=ids[:1024]==i
                v[i]=(bits[:1024][sel].sum()+1)/(sel.sum()+2)
            calc=np.mean((v[ids[1024:1536]]-bits[1024:])**2)
            assert abs(calc-d['loss'][j,k])<1.e-12
    b=decision(first,d['loss'])
    use=b&decision(second,compare)
    eq(b,d['build'])
    eq(use,d['switch'])
    eq(d['executed'],np.where(use[:,None],d['proposed'],d['old'][:,3584:]))
    for j,k in enumerate('LPX'):
        pos=np.flatnonzero(d['order']//8==j)
        for tag,z in [('actual',d['executed']),('proposed',d['proposed']),('pooled',d['pooled']),('oracle',d['oracle'])]:
            if k=='X' and tag=='oracle':
                eq(z[2*pos],-1)
                continue
            rate=(z==d['truth'][:,3584:]).mean(1)
            left,right=rate[2*pos].mean(),rate[2*pos+1].mean()
            for name,num in [('habit',left),('probe',right),('delta',right-left)]:
                assert abs(float(row[k+'_'+name+'_'+tag])-num)<1.e-9
    print(seed,24,'paired diagnostic tests OK')
