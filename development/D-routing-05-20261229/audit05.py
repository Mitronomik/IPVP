"""Independently check the frozen decisions, exact matched budgets and deployed search."""
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import argparse
import csv
import gzip
import io
import json
import numpy as np
from route5 import deploy, read, restore, verify_sources, v, SERIES, LIVES
from run20 import code

TYPES = ('single', 'pair', 'absent', 'noise')
POLICIES = ('C','V','D','R','J','S','cheap','uncalibrated','no_margin')
CHARGES = np.array([15062,14662,14860,0,12288,12288,12288,15062,15062])


def same(x, y):
    np.testing.assert_allclose(x, y, atol=1e-13, rtol=0)


def emit(path, content, write):
    data = content.encode()
    compressed = path.suffix == '.gz'
    if write:
        with path.open('xb') as f:
            f.write(gzip.compress(data, mtime=0) if compressed else data)
    b = path.read_bytes()
    assert (gzip.decompress(b) if compressed else b) == data


def check_calibration(z, i):
    pool = z['pool_ids'][i].reshape(480, 3, 3)
    y = z['pool_feedback'][i].reshape(480, 3)
    index = z['bins'][i].reshape(480, 2, 2)
    for menu in (1, 2):
        valid = np.array([set(m[0]) != set(m[menu]) for m in pool])
        for sign in (0, 1):
            delta = (y[:, 0]-y[:, menu]) * (1-2*sign)
            observed = valid & (delta > 1e-10)
            mean = np.minimum(.1, delta[observed]).mean() if observed.any() else 0.
            same(mean, z['sizes'][i, menu-1, sign])
            prior = observed.sum() / max(valid.sum(), 1)
            for interval in range(4):
                group = valid & (index[:, menu-1, sign] == interval)
                freq = (observed[group].sum()+16*prior)/(group.sum()+16)
                same(freq, z['table'][i, menu-1, sign, interval])


def check_choices(z, i):
    n = 4*72
    ids = z['ids'][i].reshape(n, 3, 3)
    distinct = (np.sort(ids[:, 1:]) != np.sort(ids[:, :1])).any(-1)
    raw = z['prob'][i].reshape(n, 2, 2)
    assert np.all(raw[~distinct] == 0)
    mapped = np.zeros_like(raw)
    for m in (0, 1):
        for j in (0, 1):
            values = raw[:, m, j]
            bins = np.sum(values[:, None] >= np.array([.025, .10, .25]), axis=1)
            mapped[:, m, j] = z['table'][i, m, j, bins]
    mapped[~distinct] = 0
    mapped /= np.maximum(1, mapped.sum(2, keepdims=True))
    def scores(p):
        return np.column_stack((np.zeros(n), (p * z['sizes'][i] * [1,-1]).sum(2)))
    paid, direct = scores(mapped), scores(raw)
    costs = z['cost'][i].reshape(n, 3)
    v_score = np.column_stack((np.zeros(n), z['gain'][i].reshape(n, 2)))
    d_score = np.column_stack((np.zeros(n), z['direct'][i].reshape(n, 2)))
    chosen = z['decision'][i].reshape(n, 3, len(POLICIES))
    candidate = z['candidate'][i].reshape(n, 3)
    margins = z['margin'][i].reshape(n, 3)
    ix = np.arange(n)
    for t, rate in enumerate([0., .003, .012]):
        fee = rate * costs / 1e6
        ref = (v_score-fee).argmax(1)
        other = (np.sort(ids) != np.sort(ids[ix, ref])[:, None, :]).any(-1)
        def challenge(score):
            adjusted = score-fee
            best = np.where(other, adjusted, -np.inf).argmax(1)
            alt = np.where(other.any(1), best, ref)
            return alt, adjusted[ix, alt]-adjusted[ix, ref]
        a, b = challenge(paid)
        c, e = challenge(direct)
        np.testing.assert_array_equal(candidate[:, t], a)
        same(margins[:, t], b)
        modes = np.column_stack([np.where(b>.00025, a, ref), ref, (d_score-fee).argmax(1),
                                np.zeros(n), np.ones(n), 2*np.ones(n), costs.argmin(1),
                                np.where(e>.00025, c, ref), np.where(b>0, a, ref)])
        np.testing.assert_array_equal(modes, chosen[:, t])


def audit(folder, write):
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_sources()
    z = read(folder)
    summary = json.loads((folder/'summary.json').read_text())
    main = summary['panels'][1]
    n = len(z['seeds'])
    assert n == 48
    libraries = {tuple(sorted(w)) for w in z['books'].reshape(-1, 24)}
    assert len(libraries) == 432
    same(z['split'][:, :, [0, 4]] - z['split'][:, :, [1, 5]], z['weights'])
    print('432 unique unordered libraries. Prior linear identity verified.')
    trace = io.StringIO()
    table = csv.writer(trace, lineterminator='\n')
    table.writerow(['series','i','exam','task','type','law',*POLICIES,'candidate','margin',
                    'mse_R','mse_J','mse_S','cost_R','cost_J','cost_S','strict_C'])
    whole = io.StringIO()
    lines = csv.writer(whole, lineterminator='\n')
    lines.writerow(['series','i','switched','movable','effective','strict_C',
                    *['loss_'+key for key in POLICIES],'permuted','fixed_budget',
                    'one_candidate','all_routes'])
    old = v.Window.scores
    calls = []
    def measured(w, choices):
        calls.append(len(choices))
        return old(w, choices)
    trajectories, seen, original = [], [], []
    for i, seeds in enumerate(z['seeds']):
        check_calibration(z, i)
        check_choices(z, i)
        series = SERIES[i//LIVES]
        ranker, model = restore(z, i)
        prior = {tuple(sorted(k.split('+'))) for key in ('joint_laws', 'pool_laws')
                 for k in z[key][i].ravel() if '+' in k}
        groups = defaultdict(list)
        losses, potential = [], []
        switched = strict = 0
        for e, seed in enumerate(seeds[5:]):
            seed = int(seed)
            book = v.library(seed)
            rows, recipe = v.world(seed, book, True)
            assert recipe['hash'] == z['hash'][i, e] and book == z['books'][i, e+5].tolist()
            with patch.object(v.Window, 'scores', measured):
                for t, (kind, truth, x, y, target) in enumerate(rows):
                    key = (i, e, t)
                    assignment = z['decision'][key][1]
                    selected, base = assignment[:2]
                    cand = z['candidate'][key][1]
                    err, cost = z['mse'][key], z['cost'][key]
                    before = len(calls)
                    r, graph, price = deploy(book, x[:48].copy(), y[:48].copy(), ranker, model, .003)
                    assert calls[before:] == [61] and r == selected and price == cost[r]
                    actual = np.mean((graph.predict(x[64:])-target)**2)
                    assert actual == err[r] and np.array_equal(code(graph.keys, book), z['active'][key][r])
                    accepted = len(truth) == 2 and set(graph.keys)==set(truth) and z['best'][key][r]-actual>=.02
                    assert accepted == z['strict'][key][r]
                    law = z['laws'][key]
                    table.writerow([series,i%LIVES,seed,t,TYPES[kind],law,*['RJS'[j] for j in assignment],
                                    'RJS'[cand],z['margin'][key][1],*err,*cost,int(accepted)])
                    if kind != 1:
                        continue
                    strict += int(accepted)
                    switch = selected != base
                    switched += int(switch)
                    net = err[assignment]+.003*(cost[assignment]+CHARGES)/1e6
                    losses.append(net)
                    flags = (base, cand, int(cost[cand]-cost[base]))
                    groups[flags].append((switch, err[base]-err[cand]))
                    best = err+.003*(cost+15062)/1e6
                    potential.append([min(best[base], best[cand]), best.min()])
                    seen.append(tuple(sorted(law.split('+'))) in prior)
                    original.append(net)
        movable = effective = 0
        shuffle = matched = 0.
        for group in groups.values():
            m = sum(int(s) for s, _ in group)
            if 0 < m < len(group):
                movable += m
                effective += sum(bool(s and abs(delta)>1e-10) for s, delta in group)
            values = [d for _, d in group]
            actual = sum(d for s, d in group if s)
            shuffle += actual - m*np.mean(values)
            matched += actual - sum(sorted(values, reverse=True)[:m])
        assert len(losses) == 96
        values = np.mean(losses, axis=0)
        row = [switched,movable,effective,strict,*values,values[0]+shuffle/96,
               values[0]+matched/96,*np.mean(potential, axis=0)]
        trajectories.append(row)
        lines.writerow([series,i%LIVES,*row])
    total = np.sum(trajectories, axis=0)
    avg = np.mean(trajectories, axis=0)
    assert len(calls) == 13824
    for j,key in enumerate(('switched','movable','moved_effective')):
        assert total[j] == main['effects'][key]
    assert total[3] == main['policies']['C']['strict']
    for j, method in enumerate(POLICIES):
        same(avg[4+j], main['policies'][method]['net_pair'])
    for j, tag in enumerate(('permutation','fixed_budget','one_candidate','all_routes')):
        same(avg[13+j], main['bounds'][tag]['net'])
    print('All choices across three tariffs and calibration tables verified.')
    print('13 824 deployments, one 61-graph search each. Matched budget means verified.')
    print('Repeated unordered pairs of program strings', sum(seen), 'of', len(seen))
    keep = ~np.array(seen)
    print('Exploratory loss on remaining pairs in policy order', np.mean(np.array(original)[keep], axis=0))
    emit(folder.parent/'tasks.csv.gz', trace.getvalue(), write)
    emit(folder.parent/'trajectories.csv', whole.getvalue(), write)
    print('Both tables verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    audit(args.folder, args.write)
