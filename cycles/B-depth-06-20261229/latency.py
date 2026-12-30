"""Descriptive CPU test of controller choice only. Runs independently of training."""
import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import depth6 as d

NAMES = d.ARMS[:4]


def parameters(pair):
    return [tuple(t.detach().numpy().copy() for t in network.parameters()) for network in pair]


def evaluate(features, weights):
    hidden, b1, output, b2 = weights
    return np.tanh(features @ hidden.T + b1) @ output.T + b2


def mlp(data, weights):
    first, potential, _, _, _, _, _ = data
    scores = evaluate(first, weights[0])
    proposal = (scores.argmax(1)+1).astype('int8')
    paid = scores.max(1) > 0
    idx = np.flatnonzero(paid)
    result = paid*proposal
    if len(idx):
        # Only the paid first observation may supply second-stage features.
        after = potential[idx, proposal[idx]-1]
        again = evaluate(after, weights[1]).ravel() > 0
        result[idx[again]] = 3
    return result


def rule(data, tables):
    _, _, t, confidence, strength, offer, later = data
    bound, c1, c3, low_c, low_i = tables[t]
    proposal = np.where(strength >= np.where(offer == 1, c1, c3), 1, 2).astype('int8')
    paid = confidence <= bound
    result = paid*proposal
    idx = np.flatnonzero(paid)
    if len(idx):
        after = later[idx, proposal[idx]-1]
        again = after <= np.where(proposal[idx] == 1, low_c, low_i)
        result[idx[again]] = 3
    return result


def prepare(archive, batch):
    x, p, offer = [archive['base_'+k][:256] for k in ('x', 'p', 'offer')]
    chunks, truth = [], []
    for j, t in enumerate(d.T):
        f = d.d5.before(x, p[:, 0], offer, t)
        g = np.stack([d.d5.after(f, p[:, 0], np.full(len(x), a), p[:, a]).numpy()
                      for a in (1, 2)], axis=1)
        for i in range(32 if batch == 1 else 1):
            sl = slice(i, i+batch)
            chunks.append((f.numpy()[sl], g[sl], j, abs(p[sl, 0]-.5), abs(x[sl, 5]),
                           offer[sl], abs(p[sl, 1:3]-.5)))
            truth.append(archive['base_choices'][sl, j, :4])
    return chunks, np.vstack(truth)


def timed(function, args, chunks):
    start = perf_counter_ns()
    for chunk in chunks:
        function(chunk, args)
    return perf_counter_ns()-start


def run(folder, dest, smoke):
    d.d5.prev.setup()
    generator = np.random.default_rng(46599)
    rows = []
    for seed in ((946010,) if smoke else d.SEEDS):
        with np.load(folder / f'line{seed}.npz', allow_pickle=False) as archive:
            teacher, table, _ = d.teacher(int(archive['key'])+4000)
            policies = [(mlp, parameters(pair)) for pair in (
                d.restore(archive, 'student_', 4), teacher, d.restore(archive, 'direct_', 4))]
            policies.append((rule, table))
            for batch in (1, 256):
                chunks, truth = prepare(archive, batch)
                mismatch = []
                for i, (function, args) in enumerate(policies):
                    actual = np.concatenate([function(chunk, args) for chunk in chunks])
                    mismatch.append(int((actual != truth[:, i]).sum()))
                    timed(function, args, chunks)
                for repeat in range(7):
                    for position, i in enumerate(generator.permutation(4)):
                        ns = timed(*policies[i], chunks)
                        rows.append(dict(seed=seed, batch=batch, repeat=repeat, order=position,
                                         policy=NAMES[i], n=len(truth), nanoseconds=ns,
                                         decision_mismatch=mismatch[i]))
    meta = dict(python=platform.python_version(), numpy=np.__version__, machine=platform.machine(),
                system=platform.system(), release=platform.release(), clock='perf_counter_ns',
                threads={k: os.getenv(k) for k in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                                                    'MKL_NUM_THREADS', 'OMP_NUM_THREADS')})
    for batch in (1, 256):
        entries = [r for r in rows if r['batch'] == batch]
        values = {}
        for name in NAMES:
            own = [r for r in entries if r['policy'] == name]
            values[name] = np.median(np.array([r['nanoseconds']/r['n'] for r in own])
                                     .reshape(-1, 7), axis=1)
        meta[str(batch)] = {name: dict(ns_per_case=float(np.median(v)),
                                  teacher_over_policy=float(np.median(values['teacher']/v)),
                                  faster_than_teacher=int((v < values['teacher']).sum()),
                                  decision_mismatch=sum(r['decision_mismatch'] for r in entries
                                                  if r['policy'] == name and r['repeat'] == 0))
                            for name, v in values.items()}
    for suffix in ('.csv', '.json'):
        if dest.with_suffix(suffix).exists():
            raise FileExistsError('Specify a new output prefix')
    with dest.with_suffix('.csv').open('x', newline='') as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    with dest.with_suffix('.json').open('x') as f:
        print(json.dumps(meta, indent=2, allow_nan=False), file=f)
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.folder, args.prefix, args.smoke)
