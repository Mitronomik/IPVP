"""Check the frozen raw archives, requests, attainable lengths and purchase decisions."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run57 import (ROOT,A,B56,B55,read,cohort,np,ag,a,g,hashlib,repair_pool,
                   digest,outcome,panel,subset)
from score55 import NOVEL,SIZE,generate

eq = np.testing.assert_array_equal


def load(root,seed,path):
    raw = root/f'artifacts/generator_{seed}.zip'
    h,d = read(raw)
    assert h['base']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert all(np.isfinite(v).all() for v in d.values())
    record = f'{seed} fit OK {len(d)} arrays {hashlib.sha256(raw.read_bytes()).hexdigest()}'
    assert record in (root/'audit/fit.log').read_text().splitlines()
    return h,d,read(path)[1]


def verify_plan(d,theta,arm,aux):
    old = d['old']
    lengths = d[arm+'_lengths']
    prop = bool(d[arm+'_proposed'][0])
    req = d[arm+'_requests']
    if arm=='wide':
        eq(lengths,g.DOMAIN)
    else:
        assert len(set(lengths))==len(lengths)==21 and set(lengths)<=set(g.DOMAIN)
        if not prop:
            eq(lengths,old)
    if prop and arm in ('learned','linear'):
        trace = d[arm+'_trace'] if aux else d[arm+'_trace'][-1]
        eq(g.generate(trace[None,4:],old)[0],lengths)
        assert np.max(abs(old-lengths))<=8
    used = [(m,j) for m,j in req if m>=0]
    assert len({m for m,j in used})==len(used)<=4
    assert all(m in lengths and 0<=j<m for m,j in used)
    obs = outcome(theta,req)
    confirmed = prop and any(m not in old and r[0]>0 for (m,j),r in zip(req,obs))
    return used,obs,confirmed


def primary(seed):
    h,d,b = load(ROOT,seed,B56/f'artifacts/tester_{seed}.zip')
    z = d['start']
    eq(z,b['self_final'])
    eq(d['old'],ag.OPEN)
    eq(h['history'],[[int(m),int(j)] for m,j in b['self_log'][:,1:3]] if len(b['self_log']) else [])
    pool = repair_pool(seed,z)
    eq(d['pool_hash'],digest(pool))
    repair = ag.Repair(pool,int(a.masks(z,32)[0].sum()))
    for arm in g.ARMS:
        used,obs,confirmed = verify_plan(d,z,arm,False)
        eq(d[arm+'_responses'],obs)
        eq(d[arm+'_installed'],d[arm+'_lengths'] if confirmed else d['old'])
        choice = repair.select(list(map(tuple,h['history']))+used) if (obs[:,0]>0).any() else (-1,0,0.)
        eq(d[arm+'_choice'],choice)
        eq(d[arm+'_final'],pool[choice[0]] if choice[0]>=0 else z)
    for m in range(8,129):
        for theta in [d['learned_final']]+([z] if m in ag.OPEN else []):
            masks = a.masks(theta,m)
            assert masks.any(1).all() and not masks.all(0).any()


def auxiliary(seed,cases):
    h,d,b = load(A,seed,B55/f'artifacts/recovery_{seed}.zip')
    eq(d['indices'],list(panel(b['pool'])))
    assert len(np.unique(b['pool'][d['indices']],axis=0))==h['cases']
    for i,k in enumerate(d['indices']):
        piece = {key:v[i] for key,v in d.items() if key not in ('indices','hidden')}
        old = subset(seed,k)
        eq(piece['old'],old)
        z = b['pool'][k]
        bad = set()
        for m in range(8,65):
            pair = a.masks(z,m)
            if not pair.any(1).all() or pair.all(0).any():
                bad.add(m)
        row = cases.loc[(seed,k)]
        assert row.group==('reachable' if set(old)&bad else 'hidden' if bad else 'clean')
        for arm in g.ARMS:
            used,obs,confirmed = verify_plan(piece,z,arm,True)
            assert confirmed==row[arm+'_installed'] and len(used)==row[arm+'_calls']
            assert (obs[:,0]>0).any()==row[arm+'_hit']


def check():
    assert not set(cohort(ROOT))&set(cohort(A))
    for root in ROOT,A:
        assert (root/'audit/fit.log').read_text().replace(' fit ',' replay ')==(root/'audit/replay.log').read_text()
    for seed in cohort(ROOT):
        primary(seed)
    print('Primary archives, real intervention responses, decisions to install, repair choices and masks OK')
    cases = pd.read_csv(A/'results/cases.csv').set_index(['seed','index'])
    assert cases.index.is_unique
    for seed in cohort(A):
        auxiliary(seed,cases)
    print('Transfer archives, group assignments, generator replay and requests OK',len(cases))
    test = pd.read_csv(ROOT/'results/test.csv.gz')
    assert len(test)==len(cohort(ROOT))*len(NOVEL)*3*7
    for seed in cohort(ROOT):
        for n in NOVEL:
            rows = test[(test.seed==seed)&(test.n==n)]
            tape = digest(*generate(seed,574,n,SIZE)).tobytes().hex()
            assert len(rows)==21 and (rows.tape==tape).all()
            by = rows.set_index(['method','price'])
            assert by.index.is_unique
            pd.testing.assert_frame_equal(by.loc['base'],by.loc['learned'],check_exact=True)
    print('Input streams and paired decisions, payments and costs OK',len(test)//7)


if __name__=='__main__':
    check()
