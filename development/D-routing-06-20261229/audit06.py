"""Audit each pre-search decision and re-score the equal-price comparison by groups."""
import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from route6 import verify_sources, read, prior, deploy, v, LIVES, SERIES
from run20 import code

METHOD = ('U','C','V','D','R','J','S')
CHARGE = np.array([15062,15062,14662,14860,0,12288,12288])


def rechoose(model, features, ids, costs):
    h = model.embed(features[None])
    v_scores = (h @ model.weights).ravel()
    raw = (h @ model.split).reshape(2, 4)
    dmag = np.clip(raw[:, :2], 0, .1)
    p = np.clip(raw[:, 2:], 0, 1)
    p /= np.maximum(1, p.sum(1, keepdims=True))
    c = np.zeros_like(p)
    sets = list(map(set, ids))
    for j in (0,1):
        if sets[0] == sets[j+1]:
            v_scores[j] = 0
            dmag[j] = 0
            p[j] = 0
            continue
        for sign in (0,1):
            b = sum(p[j,sign] >= edge for edge in (.025,.1,.25))
            c[j,sign] = model.table[j,sign,b]
        c[j] /= max(1, c[j].sum())
    def score(vals):
        return np.r_[0., vals[:,0]-vals[:,1]]
    plan, candidates = [], []
    for rate in (0., .003, .012):
        fee = rate*costs/1.e6
        base = np.argmax(np.r_[0., v_scores]-fee)
        d = np.argmax(score(dmag)-fee)
        eligible = [j for j in range(3) if sets[j] != sets[base]]
        chosen = []
        for prob in p, c:
            net = score(model.sizes*prob)-fee
            cand = max(eligible, key=net.__getitem__) if eligible else base
            if prob is p:
                candidates.append(cand)
            chosen.append(cand if net[cand]-net[base] > .00025 else base)
        plan.append([*chosen, base, d, 0, 1, 2])
    return np.array(plan), np.array(candidates)


def inspect(z, i, seen_books):
    ranker, model = prior.restore(z, i)
    original = v.Window.scores
    calls = []
    def measured(w, choices):
        calls.append(len(choices))
        return original(w, choices)
    groups = defaultdict(list)
    losses = []
    prior_laws = set()
    seen = []
    strict = 0
    switches = 0
    for j, number in enumerate(z['seeds'][i]):
        seed = int(number)
        book = v.library(seed)
        seen_books.add(tuple(sorted(book)))
        stream, meta = v.world(seed, book, j>=5)
        assert meta['hash'] == z['inputs'][i,j].tobytes().hex()
        if j<5:
            prior_laws.update(tuple(sorted(x.split('+'))) for x in meta['laws'] if '+' in x)
            continue
        with patch.object(v.Window, 'scores', measured):
            for t, (kind, truth, x, y, target) in enumerate(stream):
                key = (i,j-5,t)
                assert kind == z['kind'][key]
                w = v.Window(book, x[:48].copy(), y[:48].copy())
                ids, vector = v.suggestions(w, ranker)
                prices = v.prices(book, ids)
                assert np.array_equal(ids, z['ids'][key])
                assert np.array_equal(prices, z['cost'][key])
                plans, candidates = rechoose(model, vector, ids, prices)
                assert np.array_equal(plans, z['decision'][key])
                assert np.array_equal(candidates, z['candidate'][key])
                del model.table
                before = len(calls)
                pick, alt, graph, price = deploy(book, x[:48].copy(), y[:48].copy(),
                                                 ranker, model, .003)
                model.table = z['table'][i]
                assert calls[before:] == [61]
                assert (pick, alt, price) == (plans[1,0], candidates[1], prices[pick])
                assert np.array_equal(code(graph.keys, book), z['active'][key][pick])
                error = np.mean((graph.predict(x[64:])-target)**2)
                err = z['mse'][key]
                assert error == err[pick]
                if kind != 1:
                    continue
                route = plans[1]
                base = route[2]
                strict += int(z['strict'][key][pick])
                flag = pick != base
                switches += int(flag)
                grouping = (base, alt, int(prices[alt]-prices[base]))
                groups[grouping].append((flag, err[base]-err[alt]))
                losses.append(err[route] + .003*(prices[route]+CHARGE)/1.e6)
                seen.append(tuple(sorted(meta['laws'][t].split('+'))) in prior_laws)
    assert len(losses) == 96 and len(calls) == 288
    movable = effective = 0
    shuffled = best = 0.
    for block in groups.values():
        m = sum(int(s) for s, _ in block)
        if 0 < m < len(block):
            movable += m
            effective += sum(bool(s and abs(d)>1e-10) for s,d in block)
        all_gains = [d for _,d in block]
        actual = sum(d for s,d in block if s)
        shuffled += actual-m*np.mean(all_gains)
        best += actual-sum(sorted(all_gains, reverse=True)[:m])
    avg = np.mean(losses, axis=0)
    summary = [switches,movable,effective,strict,*avg,avg[0]+shuffled/96,avg[0]+best/96]
    return summary, np.asarray(losses)[~np.array(seen)]


def audit(folder, write):
    verify_sources()
    z = read(folder)
    stats = json.loads((folder/'summary.json').read_text())['panels'][1]
    earlier = {tuple(sorted(v.library(s+1000*i+j))) for s in (7100001,7200001,7300001)
               for i in range(16) for j in (100,201,202,203,204,301,302,303,304)}
    books = set()
    lines = io.StringIO()
    table = csv.writer(lines,lineterminator='\n')
    table.writerow(['series','i','switched','movable','effective','strict_U',
                    *['loss_'+name for name in METHOD],'permuted','fixed_budget'])
    summaries, novel = [], []
    for i in range(len(z['seeds'])):
        row, cases = inspect(z,i,books)
        table.writerow([SERIES[i//LIVES],i%LIVES,*row])
        summaries.append(row)
        novel.append(cases)
        if (i+1)%28 == 0:
            print(i+1, 'trajectories verified', flush=True)
    total = np.sum(summaries, axis=0)
    avg = np.mean(summaries, axis=0)
    for j, key in enumerate(('switched','movable','moved_effective')):
        assert total[j] == stats['effects'][key]
    assert total[3] == stats['policies']['U']['strict']
    for j, key in enumerate(METHOD):
        assert abs(avg[j+4]-stats['policies'][key]['net_pair']) < 1.e-13
    for j, key in enumerate(('permutation','fixed_budget')):
        assert abs(avg[j+11]-stats['bounds'][key]['net']) < 1.e-13
    print('Distinct program libraries',len(books),'overlap with stage 05',len(books & earlier))
    print('All 48 384 single deployments verified at 61 graphs each, all tariffs, candidate lists, decision codes and paired budgets checked.')
    novel = np.concatenate(novel)
    print('Exploratory subset with new unordered string pairs',len(novel))
    print('Losses on those cases in method order',novel.mean(0))
    path = folder.parent/'trajectories.csv'
    if write:
        with path.open('x') as out:
            out.write(lines.getvalue())
    assert path.read_text()==lines.getvalue()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--write',action='store_true')
    args = p.parse_args()
    audit(args.folder,args.write)
