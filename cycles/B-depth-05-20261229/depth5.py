"""B-depth-05. Learn to stop acquiring evidence at two decision points."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

OLD = Path(__file__).resolve().parents[1] / 'B-depth-04-20261229'
if not OLD.exists():
    OLD = OLD.parent / 'depth4'
sys.path.insert(0, str(OLD))
import depth4 as d4

prev = d4.prev
rng = prev.rng
SEEDS = tuple(range(45001, 45014))
TARIFFS = np.array([.005, .030, .080])
K = np.array([0, 1, 1, 2], dtype=np.int8)
GRID = np.r_[-1, np.arange(21)/40]
ARMS = ('net', 'force_first', 'force_second', 'one', 'O', 'blind', 'old', 'rule')
TESTS = ('vs_force_first', 'vs_force_second', 'vs_random', 'vs_O', 'vs_blind',
         'stop_after_C', 'stop_after_I')


def digest(*arrays):
    return np.array(hashlib.sha256(b''.join(a.tobytes() for a in arrays)).hexdigest())


def load_old(key):
    path = OLD / 'results' / f'line{key}.npz'
    hashed = hashlib.sha256(path.read_bytes()).hexdigest()
    assert f'{hashed}  results/{path.name}' in (OLD / 'SHA256SUMS').read_text().splitlines()
    model = d4.network()
    with np.load(path, allow_pickle=False) as data:
        model.load_state_dict({k: torch.tensor(data['model_'+k]) for k in model.state_dict()})
    return model.eval().requires_grad_(False), hashed


def forecast(core, x, offer, fresh):
    """Potential forecasts O, C, I, both. Only expose observed columns to a policy."""
    z = torch.Tensor(x)
    h = d4.first(core, z)
    zz = z.clone()
    zz[:, 0] += torch.Tensor(offer)
    zz[:, 4] += torch.Tensor((fresh*(np.arange(3) < offer[:, None])).sum(1))
    hh = d4.first(core, zz)
    return np.column_stack([core.read(s).numpy() for s in
                            (h, core.advance(z, h), hh, core.advance(zz, hh))])


def value(p, y, price):
    return .25 - (p.astype(float) - y[:, None])**2 - .010 - np.asarray(price)[..., None]*K


def before(x, p0, offer, price):
    return torch.cat((d4.features(x, p0, offer),
                      torch.Tensor(np.broadcast_to(price, len(x)).copy()[:, None]*10)), dim=1)


def after(features, p0, action, observed):
    add = np.column_stack((action == 2, abs(observed-.5)*2, abs(p0-observed)))
    return torch.cat((features, torch.Tensor(add)), dim=1)


def fit(core, seed, n, steps):
    """Backward training from logged random first actions, with disjoint samples."""
    archive = {}
    second = None
    for stage, name, ins, outs in ((1, 'second', 14, 1), (2, 'first', 11, 2)):
        x, y, offer, fresh, _ = d4.draw(seed, stage, n)
        p = forecast(core, x, offer, fresh)
        r = rng(seed, stage+20)
        action = r.integers(1, 3, size=n, dtype=np.int8)
        price = r.uniform(0, .1, size=n)
        rows = np.arange(n)
        f = before(x, p[:, 0], offer, price)
        g = after(f, p[:, 0], action, p[rows, action])
        u = value(p, y, price)
        if stage == 1:
            target = u[:, 3] - u[rows, action]
            inputs = g
            col = torch.zeros(n, dtype=torch.long)
        else:
            end = np.where(second(g).numpy().ravel() > 0, 3, action)
            target = u[rows, end] - u[:, 0]
            inputs = f
            col = torch.LongTensor(action - 1)
        torch.manual_seed(seed*10+stage)
        net = nn.Sequential(nn.Linear(ins, 24), nn.Tanh(), nn.Linear(24, outs))
        opt = torch.optim.Adam(net.parameters(), lr=.005)
        losses = np.empty(steps, dtype=np.float32)
        labels = torch.Tensor(target)
        batches = rng(seed, stage+30).integers(n, size=(steps, 256))
        for j, b in enumerate(batches):
            pred = net(inputs[b]).gather(1, col[b, None]).flatten()
            loss = (pred-labels[b]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses[j] = loss.detach().item()
        net.eval().requires_grad_(False)
        if stage == 1:
            second = net
        archive[name+'_loss'] = losses
        archive[name+'_action'] = action
        archive[name+'_digest'] = digest(x, y, offer, fresh, p, action, price, target, batches)
        archive.update({name+'_'+k: v.numpy() for k, v in net.state_dict().items()})
    return net, second, archive


def rule_params(x, offer, p, u):
    """Fix contingent second thresholds first, then enumerate the first thresholds."""
    adjusted = u[:, :3].copy()
    limits = []
    for a in (1, 2):
        pay = abs(p[:, a, None]-.5) <= GRID
        gains = np.where(pay, u[:, 3, None], u[:, a, None])
        j = gains.sum(0).argmax()
        adjusted[:, a] = gains[:, j]
        limits.append(GRID[j])
    scores = np.empty((len(GRID), 9, 9))
    gap = adjusted[:, 1] - adjusted[:, 2]
    for j, bound in enumerate(GRID):
        active = abs(p[:, 0]-.5) <= bound
        base = np.where(active, adjusted[:, 2], adjusted[:, 0]).sum()
        extras = []
        for size in (1, 3):
            use = active & (offer == size)
            sums = np.bincount(abs(x[use, 5]), weights=gap[use], minlength=9)
            extras.append(sums[::-1].cumsum()[::-1])
        scores[j] = base + extras[0][:, None] + extras[1][None, :]
    j, c1, c3 = np.unravel_index(scores.argmax(), scores.shape)
    return np.array([GRID[j], c1, c3] + limits), scores[j, c1, c3]/len(x)


def calibrate(core, seed, n):
    x, y, offer, fresh, _ = d4.draw(seed, 3, n)
    p = forecast(core, x, offer, fresh)
    params, scores = zip(*(rule_params(x, offer, p, value(p, y, t)) for t in TARIFFS))
    return dict(params=np.stack(params), scores=np.array(scores),
                calibration_digest=digest(x, y, offer, fresh, p))


def first_choice(first, x, p0, offer, price):
    features = before(x, p0, offer, price)
    gain = first(features).numpy()
    proposal = (gain.argmax(1)+1).astype('int8')
    return proposal, gain.max(1) > 0, features


def choose(first, second, x, p, offer, price):
    proposal, paid, features = first_choice(first, x, p[:, 0], offer, price)
    # Also evaluate the forced first purchase where the actual decision is O.
    observed = p[np.arange(len(x)), proposal]
    inputs = after(features, p[:, 0], proposal, observed)
    again = second(inputs).numpy().ravel() > 0
    forced = np.where(again, 3, proposal)
    return np.column_stack((paid*forced, forced, 3*paid, paid*proposal, paid*0)), proposal


def references(old, x, offer, p, price, params):
    gain = old(d4.features(x, p[:, 0], offer)).numpy().astype(float)
    earlier = np.where(gain.max(1) > price, gain.argmax(1)+1, 0)
    a = d4.threshold(x, p[:, 0], offer, params[:3])
    observed = p[np.arange(len(x)), a]
    bounds = np.where(a == 1, params[3], params[4])
    rule = np.where((a > 0) & (abs(observed-.5) <= bounds), 3, a)
    return np.column_stack((earlier, rule)), a


def matched(seed, stage, j, path, proposal, u):
    r = rng(seed, 10*stage+j)
    quota = K[path]
    expected = np.bincount(quota, minlength=3)
    averages = np.empty(64)
    h = hashlib.sha256()
    for i in range(len(averages)):
        q = r.permutation(quota)
        a = np.where(q == 2, 3, q*proposal)
        assert np.array_equal(expected, np.bincount(K[a], minlength=3))
        averages[i] = u[np.arange(len(path)), a].mean()
        h.update(q.tobytes())
    return averages, h.hexdigest()


def describe(seed, panel, y, p, choices, random):
    n = len(y)
    u = np.stack([value(p, y, t) for t in TARIFFS], axis=1)
    reward = np.take_along_axis(u, choices, axis=2)
    net = reward[:, :, 0]
    path = choices[:, :, 0]
    count = K[path]
    row = dict(seed=seed, panel=panel, n=n, net=net.mean(), mean_paid=count.mean())
    for arm, m in enumerate(ARMS[1:], 1):
        gap = net - reward[:, :, arm]
        row['vs_'+m] = gap[:, [0, 2]].mean() if m == 'blind' else gap.mean()
    row['vs_random'] = net.mean() - random.mean()
    for j, name in enumerate(('low', 'mid', 'high')):
        row['O_'+name] = (path[:, j] == 0).mean()
        row['paid_'+name] = count[:, j].mean()
        row['net_'+name] = net[:, j].mean()
    row['O_rise'] = row['O_high'] - row['O_low']
    row['paid_drop'] = row['paid_low'] - row['paid_high']
    for i, name in enumerate(('O', 'C', 'I', 'both')):
        mask = path == i
        row['n_'+name] = int(mask.sum())
        if i in (1, 2):
            row['stop_after_'+name] = (net-u[:, :, 3])[mask].mean() if mask.any() else None
    charge = .01*(312+360*(path > 0).mean())/288
    row['charged_vs_rule'] = row['vs_rule'] - charge
    row['charged_vs_old'] = row['vs_old'] - charge + .01*192/288
    row['passed'] = int(row['O_rise'] >= .10 and row['paid_drop'] >= .25 and
                        min(row['n_'+k] for k in ('O', 'C', 'I', 'both')) >= 200 and
                        min(row['vs_force_first'], row['vs_force_second'], row['vs_blind']) >= .002 and
                        row['vs_random'] >= .005 and row['vs_O'] >= .010 and
                        min(row['stop_after_C'], row['stop_after_I']) > 0)
    return row


def exam(seed, stage, n, core, old, first, second, params):
    x, y, offer, fresh, _ = d4.draw(seed, stage, n)
    p = forecast(core, x, offer, fresh)
    policy, proposal = zip(*(choose(first, second, x, p, offer, t) for t in TARIFFS))
    refs, rule_start = zip(*(references(old, x, offer, p, t, b) for t, b in zip(TARIFFS, params)))
    choices = np.stack([np.column_stack((a, policy[1][:, 0], b))
                        for a, b in zip(policy, refs)], axis=1).astype('int8')
    random, hashes = zip(*(matched(seed, stage, j, choices[:, j, 0], proposal[j], value(p, y, t))
                           for j, t in enumerate(TARIFFS)))
    data = dict(x=x, y=y, offer=offer, fresh=fresh, p=p, choices=choices,
                proposal=np.column_stack(proposal), rule_start=np.column_stack(rule_start),
                random=np.stack(random), random_digest=np.array(hashes))
    panel = 'base' if stage == 11 else 'new'
    return describe(seed, panel, y, p, choices, data['random']), data


def combine(rows):
    panels = {}
    for panel in ('base', 'new'):
        group = [r for r in rows if r['panel'] == panel]
        estimates = {k: d4.ci([r[k] for r in group]) for k in group[0]
                     if k not in ('seed', 'panel', 'n', 'passed')}
        n = sum(r['passed'] for r in group)
        primary = n >= 10 and all(estimates[k] is not None and estimates[k][1] > 0 for k in TESTS)
        panels[panel] = dict(passing=n, meets_criteria=primary, estimates=estimates)
    ok = panels['base']['meets_criteria']
    wins = ok and all(panels['base']['estimates']['charged_vs_'+k][1] > 0 for k in ('old', 'rule'))
    return dict(primary=ok, beats_both=wins, panels=panels)


def line(seed, small=False):
    key = 41001 if small else seed-4000
    core, hc = d4.load_core(key)
    old, ho = load_old(key+3000)
    first, second, d = fit(core, seed, 1024 if small else 65536, 20 if small else 1800)
    d.update(key=np.array(key), core_digest=np.array(hc), old_digest=np.array(ho),
             seed=np.array(seed), tariffs=TARIFFS)
    d.update(calibrate(core, seed, 256 if small else 8192))
    rows = []
    for stage, n in ((11, 4096), (12, 2048)):
        row, block = exam(seed, stage, 256 if small else n, core, old, first, second, d['params'])
        rows.append(row)
        d.update({row['panel']+'_'+k: v for k, v in block.items()})
    return rows, d


def run(folder, verify):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not verify:
        folder.mkdir(exist_ok=False)
    prev.setup()
    rows = []
    for seed in SEEDS:
        values, d = line(seed)
        path = folder / f'line{seed}.npz'
        if verify:
            with np.load(path, allow_pickle=False) as ref:
                assert set(d) == set(ref.files)
                for k, v in d.items():
                    np.testing.assert_array_equal(v, ref[k], strict=True)
        else:
            with path.open('xb') as f:
                np.savez_compressed(f, **d)
        rows.extend(values)
        print(seed, 'verified' if verify else 'complete', flush=True)
    stats = combine(rows)
    versions = dict(python=platform.python_version(), machine=platform.machine(),
                    torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                    policies=ARMS, tariffs=TARIFFS.tolist())
    for name, body in [('summary', stats), ('versions', versions)]:
        text = json.dumps(body, indent=2, allow_nan=False)+'\n'
        path = folder / (name+'.json')
        if verify:
            assert path.read_text() == text
        else:
            path.write_text(text)
    path = folder / 'lines.csv'
    if verify:
        with path.open(newline='') as f:
            assert list(csv.DictReader(f)) == [{
                k: '' if v is None else str(v) for k, v in row.items()} for row in rows]
    else:
        with path.open('x', newline='') as f:
            out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
    print('Primary', stats['primary'], 'beats both', stats['beats_both'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.destination, args.verify)
