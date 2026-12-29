"""Recompute all trial scores independently from NPZ records. NumPy only."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def eq(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-11)


def audit_line(seed, panel, z, teacher, expected):
    n = 4096 if panel == 'base' else 2048
    costs = np.array([.005, .030, .080])
    eq(z['tariffs'], costs)
    picks = z[panel+'_choices'].astype(int)
    a = picks[:, :, 0]
    proposal = z[panel+'_proposal'].astype(int)
    x, p, k, y = [z[panel+'_'+f] for f in ('x', 'p', 'offer', 'y')]
    assert picks.shape == (n, 3, 8)
    assert np.isin(k, [1, 3]).all() and np.isin(proposal, [1, 2]).all()
    assert np.isin(picks, [0, 1, 2, 3]).all()
    assert p.shape == (n, 4) and np.all((0 <= p) & (p <= 1))
    eq(a, picks[:, :, 4]*(a != 0))
    eq(picks[:, :, 5], 3*(a != 0))
    eq(picks[:, :, 6], np.zeros_like(a))
    eq(picks[:, :, 7], np.repeat(a[:, 1:2], 3, axis=1))
    idx = np.arange(n)
    eq(z['params'], teacher['params'])
    for j, (bound, c1, c3, low_c, low_i) in enumerate(teacher['params']):
        compute = abs(x[:, 5]) >= np.where(k == 1, c1, c3)
        act = np.where(compute, 1, 2)
        again = abs(p[idx, act]-.5) <= np.where(compute, low_c, low_i)
        eq(picks[:, j, 3], np.where(abs(p[:, 0]-.5) <= bound, np.where(again, 3, act), 0))
    # Reconstruct first and second decisions in NumPy. Float32 implementations
    # can differ at near-ties. Keep a count of discrepancies and bound their margins.
    near = 0
    for m, (arrays, prefix) in enumerate(((z, 'student_'), (teacher, ''), (z, 'direct_'))):
        def net(stage, features):
            tag = prefix + stage + '_'
            w, b, v, c = [arrays[tag+k] for k in ('0.weight','0.bias','2.weight','2.bias')]
            return np.tanh(features @ w.T+b) @ v.T+c
        for j, price in enumerate(costs):
            f = np.column_stack((abs(x[:, :8])/7, 2*abs(p[:, 0]-.5), k/3,
                                 np.full(n, price*10))).astype('float32')
            s = net('first', f)
            op = s.argmax(1) + 1
            if m == 0:
                wrong = op != proposal[:, j]
                assert np.all(abs(s[wrong, 0]-s[wrong, 1]) < 2e-6)
                near += int(wrong.sum())
                op = proposal[:, j]
            obs = p[idx, op]
            h = np.column_stack((f, op == 2, 2*abs(obs-.5), abs(obs-p[:, 0]))).astype('float32')
            v = net('second', h)[:, 0]
            actions = np.where(s.max(1) <= 0, 0, np.where(v > 0, 3, op))
            mismatch = actions != picks[:, j, m]
            assert np.all(~mismatch | (abs(s.max(1)) < 2e-6) | (abs(v) < 2e-6) |
                          (abs(s[:, 0]-s[:, 1]) < 2e-6))
            near += int(mismatch.sum())
    counts = (picks != 0).astype(int) + (picks == 3)
    w = .24 - (p.astype(float)-y[:, None])**2
    raw = w[idx[:, None, None], picks] - costs[None, :, None]*counts
    student = raw[:, :, 0]
    r = dict(mean_paid=counts[:, :, 0].mean(), agreement=(a == picks[:, :, 1]).mean())
    for i, key in enumerate(('student','teacher','direct','rule','force_first','force_second','O','blind')):
        if i:
            diff = (student-raw[:, :, i]).mean(0)
            r['vs_'+key] = (diff[0]+diff[-1])/2 if i == 7 else diff.mean()
        if i < 4:
            width = (4, 24, 4, 0)[i]
            mac = np.where(picks[:, :, i] > 0, 28, 13)*width
            r['reward_'+key] = raw[:, :, i].mean()
            r['mac_'+key] = mac.mean()
            r['charged_'+key] = (raw[:, :, i]-mac*.01/288).mean()
            if i:
                r['charged_vs_'+key] = r['charged_student'] - r['charged_'+key]
    r['mac_ratio'] = r['mac_student']/r['mac_teacher']
    shuffled = []
    for j, key in enumerate(('low','mid','high')):
        r['O_'+key] = (a[:, j] == 0).mean()
        r['paid_'+key] = counts[:, j, 0].mean()
        r['vs_teacher_'+key] = (student[:, j]-raw[:, j, 1]).mean()
        quota = counts[:, j, 0]
        ranked = np.array([w[:, 0].mean(), w[idx, proposal[:, j]].mean(), w[:, 3].mean()])
        shuffled.append(np.mean(ranked[quota]-costs[j]*quota))
    r['vs_random'] = r['reward_student'] - np.mean(shuffled)
    r['O_rise'] = r['O_high'] - r['O_low']
    r['paid_drop'] = r['paid_low'] - r['paid_high']
    for i, key in enumerate(('O','C','I','both')):
        r['n_'+key] = int((a == i).sum())
    limits = dict(vs_teacher=-.002, O_rise=.10, paid_drop=.25, vs_force_first=.002,
                  vs_force_second=.002, vs_O=.01, vs_blind=.002, vs_random=.005)
    r['passed'] = int(all(r[key] >= minimum for key, minimum in limits.items()) and
                      r['mac_ratio'] <= .25 and r['charged_vs_teacher'] > 0 and
                      np.bincount(a.ravel(), minlength=4).min() >= 200)
    assert set(r) == set(expected) - {'seed', 'panel', 'n'}
    for key in r:
        eq(r[key], float(expected[key]))
    assert n == int(expected['n'])
    return r, near


def audit(folder):
    old = Path(__file__).resolve().parents[1] / 'B-depth-05-20261229'
    if not old.exists():
        old = old.parent / 'depth5'
    raw = json.loads((folder/'summary.json').read_text())
    with (folder/'lines.csv').open() as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 26
    rows = {(int(r['seed']), r['panel']):r for r in csv_rows}
    for panel in ('base', 'new'):
        output = []
        discrepancies = 0
        for seed in range(46001, 46014):
            path = old/'results'/f'line{seed-1000}.npz'
            with np.load(path,allow_pickle=False) as t, np.load(folder/f'line{seed}.npz',allow_pickle=False) as z:
                assert hashlib.sha256(path.read_bytes()).hexdigest() == z['teacher_digest'].item()
                assert int(z['seed']) == seed and int(z['key']) == seed-5000
                for item, stage in [('second',1),('first',2)]:
                    a = np.random.default_rng([seed, stage+20]).integers(1,3,65536,dtype=np.int8)
                    eq(z[item+'_action'], a)
                r, near = audit_line(seed, panel, z, t, rows[seed, panel])
            output.append(r)
            discrepancies += near
        result = raw['panels'][panel]
        passing = sum(r['passed'] for r in output)
        assert passing == result['passing']
        assert set(result['estimates']) == set(output[0]) - {'passed'}
        for key, saved in result['estimates'].items():
            values = np.array([r[key] for r in output])
            m = values.mean()
            error = 2.178813*np.sqrt(np.sum((values-m)**2)/(13*12))
            eq(saved, [m, m-error, m+error])
        lo = {k:v[1] for k,v in result['estimates'].items()}
        gain = all(lo[k] > 0 for k in ('charged_vs_teacher','vs_random','vs_O','vs_blind',
                                      'vs_force_first','vs_force_second'))
        assert result['meets_criteria'] == (passing >= 10 and gain and lo['vs_teacher'] > -.002)
        assert result['distillation'] == (lo['vs_direct'] > 0)
        assert result['beats_rule'] == (lo['charged_vs_rule'] > 0)
        print(panel, 'passed', passing, 'of 13; NumPy near-tie deviations', discrepancies)
    for k in ('primary','distillation','beats_rule'):
        assert raw[k] == raw['panels']['base']['meets_criteria' if k == 'primary' else k]
    print('Verified 79,872 snapshots at three tariffs, 26 CSV rows, intervals and decisions')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    audit(Path(sys.argv[1]))
