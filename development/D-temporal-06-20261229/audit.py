"""NumPy re-evaluation from observed answers and exported weights only."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT / 'D-temporal-04-20261229'
if not PREV.exists():
    PREV = ROOT / 'time4'
loader = importlib.util.spec_from_file_location('audit04', PREV/'audit.py')
prior = importlib.util.module_from_spec(loader)
loader.loader.exec_module(prior)
POLICIES = ('net','coin','empty','I','C','rule','auto','threshold')


def forward(weights, name, x):
    x = x.astype(float)
    for i in [0, 2, 4]:
        x = x @ weights[f'{name}_{i}.weight'].T + weights[f'{name}_{i}.bias']
        if i < 4:
            x = np.tanh(x)
    return x


def check_scores(w, d, actions, addr, arm):
    # Rebuild all history summaries at once from the previous k paid outcomes.
    i, t = np.where(d['buy'])
    choice = actions[i, t] % 2
    assert np.all(actions[i, t] >= 0)
    obs = np.where(choice == addr[i, t], d['I'][i, t], d['C'][i, t])
    same = obs == d['L'][i, t]
    ok = obs == d['phase'][i, t]
    token = 4*choice + same + 2*ok
    summed = np.vstack([np.zeros((1, 8), int), (token[:, None] == np.arange(8)).cumsum(0)])
    loc = np.arange(len(t))
    first = np.searchsorted(i, i)
    history = np.stack([(summed[loc] - summed[np.maximum(first, loc-k)]) / np.sqrt(k)
                        for k in (4, 12, 32)], axis=1)
    if arm == 'empty':
        history.fill(0.)
    counts = history.reshape(len(t), 3, 2, 4).transpose(0, 2, 1, 3)
    tie = d['coin'][i, t]
    if arm == 'rule':
        c = np.rint(counts[:, :, 1]*np.sqrt(12))
        score = (1 + c[:, :, ::2].sum(2)) / (2 + c.sum(2))
        want = np.where(score[:, 1] == score[:, 0], tie, score[:, 1] > score[:, 0])
        np.testing.assert_array_equal(want, choice)
        np.testing.assert_array_equal(actions[i, t] >= 2, (d['confidence'][i, t] < .75) | same)
        return
    if arm in ('net','empty'):
        a, b = [forward(w,'select',x.reshape(len(t),24)).ravel()
                for x in (counts,counts[:,::-1])]
        assert np.all(np.where(choice == 0, a-b, b-a) >= -5.e-6)
        np.testing.assert_array_equal(choice[a == b], tie[a == b])
    if arm == 'coin':
        np.testing.assert_array_equal(choice, tie)
    if arm in ('I','C'):
        np.testing.assert_array_equal(choice == addr[i, t], arm == 'I')
    x = counts[loc, choice].reshape(len(t), 12)
    z = counts[loc, 1-choice].reshape(len(t), 12)
    pred = forward(w,'adopt',np.column_stack([x, z, d['confidence'][i,t], same]))
    diff = pred[:,1] - pred[:,0]
    act = actions[i,t] >= 2
    assert act[same].all()
    assert np.all(np.where(act, diff, -diff)[~same] >= -5.e-6)


def evaluate(folder):
    with (folder/'metrics.csv').open() as f:
        rows = {(int(r['seed']),r['mode'],r['policy']):r for r in csv.DictReader(f)}
    with (folder/'inputs.csv').open() as f:
        prov = {int(r['seed']):r for r in csv.DictReader(f)}
    with (folder/'lines.csv').open() as f:
        lines = {int(r['seed']):r for r in csv.DictReader(f)}
    all_metrics = []
    assert len(rows) == 13*16
    for key in range(860601, 860614):
        d = prior.data(folder/f'events_{key}.npz')
        w = prior.data(folder/f'weights_{key}.npz')
        old = PREV/'results'/f'weights_{key-20300}.npz'
        assert hashlib.sha256(old.read_bytes()).hexdigest() == prov[key]['gate_file_sha256']
        h = d['history'].reshape(-1,12)
        long, short = prior.recommend(h), prior.recommend(h[:, -3:])
        np.testing.assert_array_equal(long, d['L'].ravel())
        np.testing.assert_array_equal(short, d['R'].ravel())
        emb = prior.embedding(h,long)
        value = prior.forward(prior.data(old),'agent',emb,(long == short).astype(int))
        np.testing.assert_allclose(value[:,0],d['confidence'].ravel(),rtol=0,atol=2.e-6)
        paid = d['buy']
        assert paid.shape == (64,192)
        for group in (paid, ~paid):
            assert (group.reshape(4,16,192).sum(1) == 8).all()
            for k in ('I','C'):
                assert (((d[k] == d['phase']) & group).reshape(4,16,192).sum(1) == 6).all()
        delta = np.arange(192)-d['S'][:,None]
        np.testing.assert_array_equal(d['action'][0][:,delta < 0],d['action'][1][:,delta < 0])
        assert (d['action'][:,:,~paid] == -1).all()
        assert (d['action'][:,:,paid] >= 0).all() and (d['action'] <= 3).all()
        rewards = {}
        for j, mode in enumerate(('stable','change')):
            addr = (d['start'][:,None]+j*(delta >= 0))%2
            for index, name in enumerate(POLICIES):
                a = d['action'][j,index if index < 6 else 0]
                if index < 6:
                    check_scores(w,d,a,addr,name)
                select = a%2 == addr
                advice = np.where(select, d['I'], d['C'])
                adopt = a >= 2
                if name == 'auto':
                    adopt = paid
                if name == 'threshold':
                    adopt = paid & (d['confidence'] < .75)
                final = np.where(adopt,advice,d['L'])
                u = (np.sum(final == d['phase']) - .15*paid.sum())/paid.size
                row = rows[key,mode,name]
                assert abs(float(row['reward']) - u) < 1.e-12
                rewards[mode,name] = u
                if mode == 'change' and name == 'net':
                    keep = paid & (advice != d['L']) & (d['L'] == d['phase'])
                    fix = paid & (advice != d['L']) & (advice == d['phase'])
                    n = min(keep.sum(),fix.sum())
                    gap = adopt[fix].mean() - adopt[keep].mean()
                    before = select[paid & (delta < 0) & (delta >= -48)].mean()
                    early = select[paid & (delta >= 0) & (delta < 16)].mean()
                    late = select[:,-48:][paid[:,-48:]].mean()
        line = [rewards['change','net'] - rewards['change',k] for k in ('auto','coin')]
        line.extend([before,late,late-early,gap])
        passed = n >= 100 and np.all(np.array(line) >= [.015,.005,.60,.60,.15,.25])
        assert str(bool(passed)) == lines[key]['passed']
        all_metrics.append(line+[int(passed)])
    vals = np.array(all_metrics)
    intervals = vals.mean(0) - 2.178813*vals.std(0,ddof=1)/np.sqrt(13)
    passed = int(vals[:,-1].sum())
    primary = passed >= 10 and (intervals[:6] > [0,0,.5,.5,0,0]).all()
    result = json.loads((folder/'summary.json').read_text())
    assert result['passing'] == passed and result['primary'] == primary
    print('NumPy verification passed for 13 lines, 159744 inputs, 159744 paired payments,')
    print('958464 address and adoption decisions across six policies, 208 reward rows.')
    print('Confidence tolerance 2e-6, score sign tolerance 5e-6, reward tolerance 1e-12.')
    print('Qualified lines:', passed, 'Primary:', bool(primary))


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('Run without -O')
    evaluate(Path(sys.argv[1]))
