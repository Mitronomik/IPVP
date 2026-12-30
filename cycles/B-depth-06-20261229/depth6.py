"""B-depth-06: paired compression by value distillation and by outcome learning."""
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

OLD = Path(__file__).resolve().parents[1] / 'B-depth-05-20261229'
if not OLD.exists():
    OLD = OLD.parent / 'depth5'
sys.path.insert(0, str(OLD))
import depth5 as d5

d4 = d5.d4
SEEDS = tuple(range(46001, 46014))
ARMS = ('student', 'teacher', 'direct', 'rule', 'force_first', 'force_second', 'O', 'blind')
WIDTHS = (4, 24, 4, 0)
T = d5.TARIFFS
K = d5.K
CRITERIA = dict(vs_teacher=-.002, vs_force_first=.002, vs_force_second=.002,
                vs_O=.010, vs_blind=.002, vs_random=.005)


def model(width, name):
    ins, outs = (11, 2) if name == 'first' else (14, 1)
    return nn.Sequential(nn.Linear(ins, width), nn.Tanh(), nn.Linear(width, outs))


def restore(data, prefix, width):
    pair = []
    for name in ('first', 'second'):
        m = model(width, name)
        m.load_state_dict({k: torch.tensor(data[prefix+name+'_'+k]) for k in m.state_dict()})
        pair.append(m.eval().requires_grad_(False))
    return pair


def teacher(key):
    path = OLD / 'results' / f'line{key}.npz'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert f'{digest}  results/{path.name}' in (OLD / 'SHA256SUMS').read_text().splitlines()
    with np.load(path, allow_pickle=False) as data:
        return restore(data, '', 24), data['params'], digest


def train(core, teachers, seed, n, steps):
    """Same initial values, features, logged first actions and batches for both arms."""
    state = {}
    students, direct = {}, {}
    idx = np.arange(n)
    for stage, name in ((1, 'second'), (2, 'first')):
        x, y, offer, fresh, _ = d4.draw(seed, stage, n)
        p = d5.forecast(core, x, offer, fresh)
        r = d5.rng(seed, stage+20)
        a = r.integers(1, 3, size=n, dtype=np.int8)
        price = r.uniform(0, .1, size=n)
        batch = d5.rng(seed, stage+30).integers(n, size=(steps, 256))
        f = d5.before(x, p[:, 0], offer, price)
        g = d5.after(f, p[:, 0], a, p[idx, a])
        u = d5.value(p, y, price)
        if stage == 1:
            inp = g
            cols = torch.zeros(n, dtype=torch.long)
            target = u[:, 3] - u[idx, a]
        else:
            inp = f
            cols = torch.LongTensor(a-1)
            end = np.where(direct['second'](g).numpy().ravel() > 0, 3, a)
            target = u[idx, end] - u[:, 0]
        soft = teachers[2-stage](inp).gather(1, cols[:, None]).flatten()
        state[name+'_digest'] = d5.digest(x, y, offer, fresh, p, a, price, target, soft.numpy(), batch)
        state[name+'_action'] = a
        for arm, nets, labels in (('student', students, soft), ('direct', direct, torch.Tensor(target))):
            torch.manual_seed(seed*10+stage)
            net = model(4, name)
            optimizer = torch.optim.Adam(net.parameters(), lr=.005)
            losses = np.empty(steps, dtype=np.float32)
            for i, b in enumerate(batch):
                out = net(inp[b]).gather(1, cols[b, None]).flatten()
                loss = (out-labels[b]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses[i] = loss.detach().item()
            nets[name] = net.eval().requires_grad_(False)
            tag = arm+'_'+name+'_'
            state[tag+'loss'] = losses
            state.update({tag+k: v.numpy() for k, v in net.state_dict().items()})
    return [[nets['first'], nets['second']] for nets in (students, direct)], state


def rule(x, offer, p, params):
    a = d4.threshold(x, p[:, 0], offer, params[:3])
    forecast = p[np.arange(len(x)), a]
    bounds = np.where(a == 1, params[3], params[4])
    return np.where((a > 0) & (abs(forecast-.5) <= bounds), 3, a)


def decisions(nets, params, x, offer, p):
    plans, proposals = [], []
    for j, t in enumerate(T):
        (student, prop), (mentor, _), (direct, _) = (
            d5.choose(*pair, x, p, offer, t) for pair in nets)
        threshold = rule(x, offer, p, params[j])
        plans.append(np.column_stack((student[:, 0], mentor[:, 0], direct[:, 0], threshold,
                                      student[:, 1], student[:, 2], student[:, 4])))
        proposals.append(prop)
    choices = np.stack([np.column_stack((a, plans[1][:, 0])) for a in plans], axis=1)
    return choices.astype('int8'), np.stack(proposals, axis=1)


def summarize(seed, panel, y, p, choices, proposal):
    u = np.stack([d5.value(p, y, t) for t in T], axis=1)
    scores = np.take_along_axis(u, choices, 2)
    a = choices[:, :, 0]
    net = scores[:, :, 0]
    quota = K[a]
    row = dict(seed=seed, panel=panel, n=len(y), mean_paid=quota.mean(),
               agreement=(a == choices[:, :, 1]).mean())
    for i, name in enumerate(ARMS):
        gap = net-scores[:, :, i]
        if i:
            row['vs_'+name] = gap[:, [0, 2]].mean() if name == 'blind' else gap.mean()
        if i < 4:
            mac = WIDTHS[i]*(13+15*(choices[:, :, i] > 0).mean())
            row['mac_'+name] = mac
            row['reward_'+name] = scores[:, :, i].mean()
            row['charged_'+name] = row['reward_'+name] - mac*.010/288
            if i:
                row['charged_vs_'+name] = row['charged_student'] - row['charged_'+name]
    row['mac_ratio'] = row['mac_student']/row['mac_teacher']
    for j, tag in enumerate(('low', 'mid', 'high')):
        row['O_'+tag] = (a[:, j] == 0).mean()
        row['paid_'+tag] = quota[:, j].mean()
        row['vs_teacher_'+tag] = (net[:, j]-scores[:, j, 1]).mean()
    row['O_rise'] = row['O_high'] - row['O_low']
    row['paid_drop'] = row['paid_low'] - row['paid_high']
    counts = np.bincount(a.ravel(), minlength=4)
    for i, name in enumerate(('O', 'C', 'I', 'both')):
        row['n_'+name] = int(counts[i])
    single = np.take_along_axis(u, proposal[:, :, None], 2)[:, :, 0]
    rand = sum((quota == k).mean(0)*v.mean(0) for k, v in
               enumerate((u[:, :, 0], single, u[:, :, 3])))
    row['vs_random'] = net.mean() - rand.mean()
    row['passed'] = int(row['mac_ratio'] <= .25 and row['O_rise'] >= .10 and
                        row['paid_drop'] >= .25 and min(counts) >= 200 and
                        row['charged_vs_teacher'] > 0 and
                        all(row[k] >= threshold for k, threshold in CRITERIA.items()))
    return row


def combine(rows):
    panels = {}
    for panel in ('base', 'new'):
        group = [r for r in rows if r['panel'] == panel]
        stats = {k: d4.ci([r[k] for r in group]) for k in group[0]
                 if k not in ('seed', 'n', 'panel', 'passed')}
        n = sum(r['passed'] for r in group)
        bounds = dict.fromkeys(CRITERIA, 0.)
        bounds.update(vs_teacher=-.002, charged_vs_teacher=0.)
        meets = n >= 10 and all(stats[k][1] > limit for k, limit in bounds.items())
        panels[panel] = dict(passing=n, meets_criteria=meets, estimates=stats,
                            distillation=stats['vs_direct'][1] > 0,
                            beats_rule=stats['charged_vs_rule'][1] > 0)
    base = panels['base']
    return dict(primary=base['meets_criteria'], distillation=base['distillation'],
                beats_rule=base['beats_rule'], panels=panels)


def line(seed, small=False):
    key = 41001 if small else seed-5000
    core, hc = d4.load_core(key)
    mentor, params, ht = teacher(key+4000)
    (student, direct), data = train(core, mentor, seed, 1024 if small else 65536,
                                    20 if small else 1800)
    nets = (student, mentor, direct)
    data.update(key=np.array(key), seed=np.array(seed), core_digest=np.array(hc),
                teacher_digest=np.array(ht), params=params, tariffs=T)
    rows = []
    for stage, panel, n in [(11, 'base', 4096), (12, 'new', 2048)]:
        x, y, offer, fresh, _ = d4.draw(seed, stage, 256 if small else n)
        p = d5.forecast(core, x, offer, fresh)
        choices, proposal = decisions(nets, params, x, offer, p)
        rows.append(summarize(seed, panel, y, p, choices, proposal))
        block = dict(x=x, y=y, offer=offer, fresh=fresh, p=p, choices=choices, proposal=proposal)
        data.update({panel+'_'+k: v for k, v in block.items()})
    return rows, data


def run(folder, verify, smoke):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not verify:
        folder.mkdir(exist_ok=False)
    d5.prev.setup()
    rows = []
    for seed in ((946010,) if smoke else SEEDS):
        values, data = line(seed, smoke)
        path = folder / f'line{seed}.npz'
        if verify:
            with np.load(path, allow_pickle=False) as ref:
                assert set(data) == set(ref.files)
                for k, v in data.items():
                    np.testing.assert_array_equal(v, ref[k], strict=True)
        else:
            with path.open('xb') as f:
                np.savez_compressed(f, **data)
        rows.extend(values)
        print(seed, 'verified' if verify else 'complete', flush=True)
    stats = combine(rows) if not smoke else dict(smoke=True)
    versions = dict(python=platform.python_version(), machine=platform.machine(),
                    torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                    policies=ARMS, tariffs=T.tolist(),
                    params={name: sum(p.numel() for k in ('first','second')
                                      for p in model(w, k).parameters())
                            for name, w in zip(ARMS, WIDTHS) if w})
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
                k: str(v) for k, v in row.items()} for row in rows]
    else:
        with path.open('x', newline='') as f:
            out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
    print({k: v for k, v in stats.items() if k != 'panels'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.destination, args.verify, args.smoke)
