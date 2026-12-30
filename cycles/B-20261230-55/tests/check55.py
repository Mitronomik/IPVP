"""Cross-check raw observations, predictor coefficients, selection and test streams."""
from pathlib import Path
import sys
import hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run55 import ROOT,COHORT,read,parents,digest,mon,a
from extend55 import A,MAIN,SIZES
from score55 import NOVEL,SIZE,generate,PRICE,TOL


def archives(root,prefix,rows):
    fit = (root/'audit/fit.log').read_text()
    assert fit.replace(' fit ',' replay ')==(root/'audit/replay.log').read_text()
    assert len(rows)==len(fit.splitlines())
    total = 0
    for row,line in zip(rows,fit.splitlines()):
        f = line.split()
        assert row['seed']==f[0]
        path = root/f'artifacts/{prefix}_{f[0]}.zip'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==f[-1]
        _,d = read(path)
        assert len(d)==int(f[3]) and all(np.isfinite(v).all() for v in d.values())
        total += len(d)
    print(prefix,len(rows),'archives',total,'arrays',flush=True)


def network(d,seed,tag,theta):
    # Direct per-example computation without grouping repeated inputs.
    x = mon.probe(seed,0)
    left,right = a.masks(theta,32)
    y = np.column_stack([x[:,left].mean(1),x[:,right].mean(1),x.mean(1)])[:,d['order']]
    z = (y-d[tag+'_center'])/d[tag+'_scale']
    width = mon.N
    gains = []
    for i in range(3):
        others = [j for j in range(3) if j!=i]
        h = np.column_stack((np.ones(len(z)),np.tanh(z[:,i,None]*d['hidden'][0]+d['hidden'][1])))
        coeff = d[tag+'_beta'][i]
        train = h[:width]
        grad = train.T @ (train @ coeff-z[:width,others])/width + 1.e-5*coeff
        assert np.max(np.abs(grad))<1e-10
        truth = z[width:,others]
        gains.append(1-((h[width:] @ coeff-truth)**2).sum(0)/(truth**2).sum(0))
    np.testing.assert_allclose(gains,d[tag+'_skill'],atol=1.e-11,rtol=0)


def verify_line(row):
    seed = int(row['seed'])
    h,d = read(ROOT/f'artifacts/recovery_{seed}.zip')
    base,p,tr,va = parents(seed)
    assert h['base']==base and h['blocks']==[98304,49152] and h['bits']==32
    assert np.array_equal(d['current'],p['full_final'])
    assert np.array_equal(d['train_hash'],digest(*tr[1:]))
    assert np.array_equal(d['valid_hash'],digest(*va[1:]))
    for tag,k in [('ref','past'),('now','current')]:
        network(d,seed,tag,d[k])
    assert np.array_equal(np.sort(d['order']),np.arange(3))
    alert = mon.detect(d['ref_score'],d['now_score'])
    assert alert==d['alarm'][0]
    assert np.array_equal(d['free'],d['pool'][d['rank'][0]])
    assert np.all(np.diff(d['scores'][d['rank']])<=0)
    if alert:
        z = d['screen_score']
        assert len(z)==h['checks']<=32
        assert all(mon.detect(d['ref_score'],v) for v in z[:-1])
        best = -1 if mon.detect(d['ref_score'],z[-1]) else d['rank'][len(z)-1]
        assert best==d['chosen'][0]
    else:
        assert d['chosen'][0]<0 and h['checks']==0
    j = d['chosen'][0]
    assert np.array_equal(d['final'],d['pool'][j] if j>=0 else d['current'])
    if row in MAIN:
        ha,r = read(A/f'artifacts/transfer_{seed}.zip')
        assert ha['base']==hashlib.sha256((ROOT/f'artifacts/recovery_{seed}.zip').read_bytes()).hexdigest()
        if j>=0:
            assert r['deep_chosen'][0]==j
        lookup = {}
        for m,num in zip(SIZES,ha['screens']):
            lookup[m] = {}
            if not num:
                continue
            assert len(r[f'test_{m}_index'])==num
            for index,score in zip(r[f'test_{m}_index'],r[f'test_{m}_score']):
                key = a.masks(d['pool'][index],m).tobytes()
                assert key not in lookup[m]
                lookup[m][key] = mon.detect(r[f'past_{m}_score'],score)
        for tag,lengths in [('deep',(32,)),('multi',SIZES)]:
            selected = r[tag+'_chosen'][0]
            ids = r[tag+'_visited']
            order = np.argsort(-d['scores'],kind='stable')
            assert np.array_equal(ids,order[:len(ids)])
            for i in ids:
                fail = any(lookup[m][a.masks(d['pool'][i],m).tobytes()] for m in lengths)
                assert fail==(i!=selected)
            assert np.array_equal(r[tag],d['pool'][selected] if selected>=0 else d['current'])
    return seed


def tapes(root,key,rows,methods):
    raw = pd.read_csv(root/'results/test.csv.gz')
    assert not raw.duplicated(['seed','method','price','n']).any()
    assert len(raw)==len(rows)*len(NOVEL)*3*len(methods)
    assert raw.blocks.between(0,2).all() and set(raw.method)==set(methods)
    lines = pd.read_csv(root/'results/lines.csv',index_col='seed')
    for seed,frame in raw.groupby('seed'):
        line = lines.loc[seed]
        for n,cell in frame.groupby('n'):
            sha = digest(*generate(int(seed),key,int(n),SIZE)).tobytes().hex()
            assert set(cell.tape)=={sha}
        for tag in methods:
            actual = frame[(frame.method==tag)&(frame.price==PRICE)].gain.mean()
            assert abs(actual-line[tag+'_gain'])<TOL
        if not line.alarm:
            for tag in ('final','multi') if key==555 else ('final',):
                assert frame[frame.method==tag].decisions.tolist()==frame[frame.method=='current'].decisions.tolist()
    print('tape',key,len(raw),'rows, matched events, gains and unchanged decisions OK')
    return set(raw.tape)


if __name__=='__main__':
    archives(ROOT,'recovery',COHORT)
    archives(A,'transfer',MAIN)
    with ProcessPoolExecutor(4) as pool:
        for seed in pool.map(verify_line,COHORT):
            print(seed,'OK',flush=True)
    primary = tapes(ROOT,554,COHORT,['free','final','current','past','manual'])
    transfer = tapes(A,555,MAIN,['final','deep','multi','past','current'])
    assert primary.isdisjoint(transfer)
    print('OK')
