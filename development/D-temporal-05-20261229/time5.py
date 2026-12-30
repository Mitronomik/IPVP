"""IPVP D-temporal-05. Choose a sensor using only feedback on earlier purchases."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
PREV = ROOT / 'D-temporal-04-20261229'
if not PREV.exists():
    PREV = ROOT / 'time4'
sys.path.insert(0, str(PREV))
import time4 as prior

SEEDS = tuple(range(850501, 850514))
T, GROUP, PRICE = 192, 8, .15
WIDTHS = (4, 12, 32)
SCALES = np.sqrt(np.array(WIDTHS, dtype='float32'))[None, None, :, None]
SELECTORS = ('net', 'empty', 'swapped')
CRITICAL = 2.178813
LIMITS = dict(gain=.006, before=.60, late=.60, recovery=.15, memory=.08)
NULL = dict(gain=0., before=.5, late=.5, recovery=0., memory=0.)


def digest(data):
    h = hashlib.sha256()
    for name in sorted(data):
        a = np.ascontiguousarray(data[name])
        h.update(repr((name, a.shape, a.dtype.str)).encode('ascii'))
        h.update(a.tobytes())
    return h.hexdigest()


def generate(seed, gate, train, lives):
    stage = 100 if train else 200
    n = lives * T
    shape = (lives, T)
    d = prior.draw(seed, stage, n, False)
    x, long, short = prior.features(d['history'])
    pred = prior.score(gate, x, x[:, -1])
    buy = pred[:, 1] - pred[:, 0] > PRICE

    # At this step only, allocate exactly as many C hits as I hits per group.
    groups = lives // GROUP
    def block(a):
        return a.reshape(groups, GROUP, T)
    truth, independent = d['phase'], d['sensor']
    hits = block(independent == truth).sum(axis=1, keepdims=True)
    order = block(long != truth) + prior.rng(seed, stage+1).random((groups, GROUP, T))
    rank = order.argsort(axis=1).argsort(axis=1)
    right = (rank < hits).ravel()
    alt = (truth + prior.rng(seed, stage+2).integers(1, 4, n, dtype=np.int8)) % 4
    dependent = np.where(right, truth, np.where(long == truth, alt, long))
    assert np.array_equal(block(dependent == truth).sum(1, keepdims=True), hits)
    a = prior.rng(seed, stage+3)
    start = (a.integers(2, size=groups) if train else a.permutation(np.arange(groups) % 2))
    onset = a.integers(80, 113, groups)
    switch = a.random(groups) < .5 if train else np.ones(groups, bool)
    coin = prior.rng(seed, stage+4).integers(2, size=shape, dtype=np.int8)
    raw = dict(history=d['history'].reshape(lives, T, 12),
               start=np.repeat(start, GROUP).astype('int8'),
               S=np.repeat(onset, GROUP).astype('int16'),
               switch=np.repeat(switch, GROUP), coin=coin)
    for k, v in dict(L=long, R=short, phase=truth, I=independent, C=dependent,
                     buy=buy, old=d['old'], new=d['new'], onset=d['onset'], shift=d['shift']).items():
        raw[k] = v.reshape(shape)
    return raw


def address(d, switched):
    change = np.arange(T) >= d['S'][:, None]
    return d['start'][:, None] ^ (change & d['switch'][:, None] & switched)


def observations(d, role, action):
    # Return only the two bits associated with a purchased address.
    reading = np.where(action == role, d['I'], d['C'])
    return (reading == d['L']).astype('int8') + 2 * (reading == d['phase'])


class Memory:
    """One row per life. At time t, counts only reflect purchases up to t-1."""
    def __init__(self, n):
        self.past = np.full((n, max(WIDTHS)), 8, dtype='int8')
        self.counts = np.zeros((n, 9, len(WIDTHS)), dtype='int16')

    def read(self):
        raw = self.counts[:, :8].reshape(-1, 2, 4, len(WIDTHS))
        return (raw.transpose(0, 1, 3, 2) / SCALES).reshape(-1, 2, 12)

    def push(self, index, actions, feedback):
        token = 4 * actions + feedback
        for j, w in enumerate(WIDTHS):
            self.counts[index, self.past[index, -w], j] -= 1
            self.counts[index, token, j] += 1
        self.past[index, :-1] = self.past[index, 1:]
        self.past[index, -1] = token


def collect(d):
    coin = d['coin']
    seen = observations(d, address(d, True), coin)
    mem = Memory(len(coin))
    xs, ys, logs = [], [], []
    for t in range(T):
        i = np.flatnonzero(d['buy'][:, t])
        a = coin[i, t]
        bit = seen[i, t]
        x = mem.read()[i]
        j = np.arange(len(i))
        xs.append(np.concatenate([x[j, a], x[j, 1-a]], axis=1))
        ys.append(bit // 2)
        logs.append(np.column_stack([i, a, bit, np.full_like(i, t)]))
        mem.push(i, a, bit)
    return dict(x=np.vstack(xs), y=np.concatenate(ys), log=np.vstack(logs))


def network():
    # The same predictor scores either address with itself in the first position.
    return nn.Sequential(nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 12),
                         nn.Tanh(), nn.Linear(12, 1))


def fit(seed, gate, smoke):
    d = generate(seed, gate, True, 32 if smoke else 384)
    experience = collect(d)
    x = torch.from_numpy(experience['x'])
    y = torch.Tensor(experience['y'])
    torch.manual_seed(seed)
    model = network()
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    batches = prior.rng(seed, 301).integers(len(x), size=(20 if smoke else 850, 512))
    losses = np.zeros(len(batches), np.float32)
    for j, ids in enumerate(batches):
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[ids])[:, 0], y[ids])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses[j] = loss.detach().item()
    state = {k: v.numpy() for k, v in model.eval().state_dict().items()}
    state['loss'] = losses
    hashes = dict(training=digest(d), observations=digest(experience),
                  batches=digest(dict(ids=batches)), purchases=int(len(y)))
    return state, hashes


def restore(state):
    model = network()
    model.load_state_dict({k: torch.from_numpy(state[k]) for k in model.state_dict()})
    return model.eval()


@torch.no_grad()
def decide(model, x, tie):
    direct = x.reshape(-1, 24)
    reverse = x[:, ::-1].reshape(-1, 24)
    a, b = model(torch.from_numpy(np.vstack([direct, reverse])))[:, 0].numpy().reshape(2, -1)
    return np.where(a == b, tie, b > a).astype('int8')


def roll(d, model, switched, policy):
    role = address(d, switched)
    mem = Memory(len(role))
    action = np.full_like(d['L'], -1)
    for t in range(T):
        i = np.flatnonzero(d['buy'][:, t])
        x = mem.read()[i]
        if policy == 'swapped':
            x = x[:, ::-1]
        elif policy == 'empty':
            x = np.zeros_like(x)
        else:
            assert policy == 'net'
        if len(i) == 0:
            continue
        a = decide(model, x, d['coin'][i, t])
        action[i, t] = a
        reading = np.where(a == role[i, t], d['I'][i, t], d['C'][i, t])
        bit = (reading == d['L'][i, t]).astype('int8') + 2 * (reading == d['phase'][i, t])
        mem.push(i, a, bit)
    return action


def evaluate(seed, gate, state, smoke):
    d = generate(seed, gate, False, 16 if smoke else 48)
    model = restore(state)
    d['action'] = np.array([[roll(d, model, mode, kind) for kind in SELECTORS]
                            for mode in (False, True)])
    pre = np.arange(T) < d['S'][:, None]
    assert np.array_equal(d['action'][0][:, pre], d['action'][1][:, pre])
    assert np.all((d['action'] >= 0) == d['buy'][None, None])
    assert np.all(d['action'][:, 1] == np.where(d['buy'], d['coin'], -1))
    return d


def delays(taken, after):
    reached = []
    censored = []
    delay = []
    for row, mask in zip(taken, after):
        choices = row[mask][:32]
        end = np.array([], int)
        if len(choices) >= 8:
            count = np.convolve(choices, np.ones(8, int), mode='valid')
            end = np.flatnonzero(count >= 6) + 8
        reached.append(bool(len(end)))
        censored.append(not len(end) and len(choices) < 32)
        delay.append(int(end[0]) if len(end) else 32)
    return dict(by32=float(np.mean(reached)), incomplete=int(sum(censored)),
                delay32=float(np.mean(delay)))


def summarize(seed, d):
    offset = np.arange(T) - d['S'][:, None]
    paid = d['buy']
    base = d['L'] == d['phase']
    i_ok = d['I'] == d['phase']
    c_ok = d['C'] == d['phase']
    windows = dict(before=(offset >= -48) & (offset < 0), early=(offset >= 0) & (offset < 16),
                   late=np.broadcast_to(np.arange(T) >= T-48, paid.shape))
    rows = []
    line = dict(seed=seed)
    summary = {}
    for mode, name in enumerate(('stable', 'change')):
        role = address(d, bool(mode))
        actions = dict(zip(SELECTORS, d['action'][mode]))
        picks = {k: a == role for k, a in actions.items()}
        picks.update(A=role == 0, B=role == 1, coin=d['coin'] == role,
                     half=np.full_like(role, .5, dtype=float), I=np.ones_like(role),
                     C=np.zeros_like(role), L=np.zeros_like(role))
        for kind, choose_i in picks.items():
            allocated = paid & (kind != 'L')
            hits = np.where(allocated, choose_i*i_ok + (1.-choose_i)*c_ok, base)
            gain = hits - PRICE * allocated
            def rate(mask):
                return float(choose_i[allocated & mask].mean()) if kind != 'L' else ''
            timing = delays(choose_i, allocated & (offset >= 0)) if kind not in ('L', 'half') else {
                'by32': '', 'incomplete': '', 'delay32': ''}
            r = dict(seed=seed, mode=name, policy=kind, requests=int(allocated.sum()),
                     accuracy=float(hits.mean()), cost=float(PRICE * allocated.mean()),
                     value=float(gain.mean()), choice_I=rate(paid),
                     paid_accuracy=float(hits[paid].mean()),
                     corrected=float(hits[paid & ~base].mean()),
                     damaged=float(1.-hits[paid & base].mean()),
                     **{k: rate(w) for k, w in windows.items()}, **timing)
            rows.append(r)
            summary[name, kind] = r
    a = summary['change', 'net']
    line.update(gain=a['value'] - summary['change', 'half']['value'],
                before=a['before'], late=a['late'], recovery=a['late'] - a['early'],
                memory=a['late'] - summary['change', 'empty']['late'])
    line.update(passed=all(line[k] >= v for k, v in LIMITS.items()),
                sensor_I=float(i_ok.mean()), sensor_C=float(c_ok.mean()),
                wrong_L_I=float(i_ok[~base].mean()), wrong_L_C=float(c_ok[~base].mean()),
                right_L_I=float(i_ok[base].mean()), right_L_C=float(c_ok[base].mean()),
                stable_late=summary['stable', 'net']['late'],
                stable_early=summary['stable', 'net']['early'],
                stable_gain=summary['stable', 'net']['value']-summary['stable', 'half']['value'])
    return rows, line


def estimate(arr):
    mean = float(np.mean(arr))
    error = CRITICAL * float(np.std(arr, ddof=1)) / np.sqrt(len(arr))
    return dict(mean=mean, lo=float(mean-error), hi=float(mean+error))


def combine(lines):
    stats = {k: estimate([row[k] for row in lines])
             for k in lines[0] if k not in ('passed', 'seed')}
    count = sum(int(row['passed']) for row in lines)
    ok = all(stats[k]['lo'] > threshold for k, threshold in NULL.items())
    return dict(lines=len(lines), passed=count, decision=bool(count >= 10 and ok),
                lower_bounds_met=bool(ok), estimates=stats)


def run(folder, check=False, smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not check:
        folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, lines, provenance = [], [], []

    def archive(name, data):
        file = folder / (name+'.npz')
        if check:
            with np.load(file, allow_pickle=False) as actual:
                assert set(data) == set(actual.files)
                for k, v in data.items():
                    np.testing.assert_array_equal(v, actual[k], strict=True)
        else:
            np.savez_compressed(file, **data)

    keys = [859997] if smoke else list(SEEDS)
    for seed, previous in zip(keys, prior.SEEDS):
        gate_file = PREV / 'results' / f'weights_{previous}.npz'
        with np.load(gate_file, allow_pickle=False) as z:
            gate = prior.restore(z, 'agent')
        state, hashes = fit(seed, gate, smoke)
        d = evaluate(seed, gate, state, smoke)
        archive(f'weights_{seed}', state)
        archive(f'events_{seed}', d)
        provenance.append(dict(seed=seed, gate_seed=previous,
                               gate_file_sha256=hashlib.sha256(gate_file.read_bytes()).hexdigest(),
                               **hashes, evaluation=digest(d), model=digest(state)))
        report, line = summarize(seed, d)
        rows.extend(report)
        lines.append(line)
        print(seed, 'verified' if check else 'complete', flush=True)
    prior.table(folder / 'metrics.csv', rows, check)
    prior.table(folder / 'lines.csv', lines, check)
    prior.table(folder / 'inputs.csv', provenance, check)
    versions = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                    threads=torch.get_num_threads(), machine=platform.machine(), seeds=keys,
                    prior_code_sha256=hashlib.sha256((PREV/'time4.py').read_bytes()).hexdigest())
    result = combine(lines) if not smoke else dict(smoke=True)
    for name, value in [('versions', versions), ('summary', result)]:
        path = folder / (name+'.json')
        text = json.dumps(value, indent=2, allow_nan=False)+'\n'
        if check:
            assert path.read_text() == text
        else:
            with path.open('x') as out:
                out.write(text)
    print({k: v for k, v in result.items() if k != 'estimates'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--check', action='store_true')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    run(args.out, args.check, args.smoke)
