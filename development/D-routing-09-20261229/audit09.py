"""Recompute the eleven decisions independently and run X as a single search."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import argparse
import csv
import io
import json
import numpy as np
from route9 import verify_sources, restore, deploy, v, LIVES, SERIES, files
from run20 import code

METHOD = ('X','F','B','Q','H','V','U','R','J','S','K')
CHARGE = np.array([15364,15364,15265,15361,15259,14662,15062,0,12288,12288,15360])


def rechoose(model, features, ids, costs):
    z = ((features-model.center)/model.scale).clip(-5.,5.)
    h = np.r_[1., z, np.tanh(z @ model.hidden)]
    sets = list(map(set,ids))
    valid = np.array([a!=b for a,b in combinations(sets,2)])
    old = np.r_[0.,(h @ model.weights)*valid[:2]]
    sign = (h @ model.split).reshape(2,2).clip(0,1)*valid[:2,None]
    sign /= np.maximum(1.,sign.sum(1,keepdims=True))
    u = np.r_[0.,(sign*model.sizes) @ [1.,-1.]]
    change = (h @ model.gate).clip(0,1)*valid
    conditional = (h @ model.effect).clip(-.1,.1)*valid
    pair = list(combinations(range(3),2))
    benefit = np.zeros((3,3))
    for (i,j),val in zip(pair,change*conditional):
        benefit[i,j],benefit[j,i] = val,-val
    plan, candidates = [], []
    for rate in (0.,.003,.012):
        fee = rate*costs/1.e6
        base = np.argmax(old-fee)
        eligible = [j for j in range(3) if sets[j]!=sets[base]]
        def pick(net):
            cand = max(eligible,key=net.__getitem__) if eligible else base
            return cand, cand if net[cand]-net[base]>.00025 else base
        cand,prev = pick(benefit[base]-fee)
        _,uncal = pick(u-fee)
        candidates.append(cand)
        if cand==base:
            p,q,b0,q0,d0 = [0.]*5
        else:
            j = pair.index(tuple(sorted((base,cand))))
            p = change[j]
            reverse = int(cand<base)
            q = np.clip(np.dot(model.sign[:,j],h),0.,1.)
            b0 = model.size_mean[j,1-reverse]
            q0 = model.sign_mean[j]
            d0 = model.size_mean[j,reverse]
            if reverse:
                q,q0 = 1.-q,1.-q0
        if rate==.003:
            scores = dict(p=p,q=q,b0=b0,q0=q0,d0=d0)
        expected_loss = np.array([q,q,q0])*p*d0
        missed = (1.-np.array([q,q0,q0]))*p*b0
        price = rate*(costs[cand]-costs[base])/1.e6
        decisions = np.where(expected_loss+price<=missed,prev,base)
        doubled = prev if min(1.,p+p)*q*d0<=.002 else base
        raw = prev if expected_loss[0]<=.002 else base
        plan.append([*decisions,doubled,prev,base,uncal,0,1,2,raw])
    return np.array(plan), np.array(candidates), scores


def inspect(z, i, seen_books):
    ranker, model = restore(z,i)
    _, only = restore(z,i)
    del only.sizes,only.split
    original = v.Window.scores
    calls = []
    def measured(w, choices):
        calls.append(len(choices))
        return original(w, choices)
    groups = defaultdict(list)
    losses = []
    prior_laws = set()
    seen = []
    evaluation = []
    strict = switches = vetoes = 0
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
                plans, candidates, scores = rechoose(model, vector, ids, prices)
                assert np.array_equal(plans,z['decision'][key])
                assert np.array_equal(candidates,z['candidate'][key])
                for name, value in scores.items():
                    assert np.max(abs(value-z[name][key])) < 1.e-12
                before = len(calls)
                pick, alt, graph, price = deploy(book, x[:48].copy(), y[:48].copy(),
                                                 ranker, only, .003)
                assert calls[before:] == [61]
                assert (pick, alt, price) == (plans[1,0], candidates[1], prices[pick])
                assert np.array_equal(code(graph.keys, book), z['active'][key][pick])
                error = np.mean((graph.predict(x[64:])-target)**2)
                err = z['mse'][key]
                assert error == err[pick]
                if kind != 1:
                    continue
                route = plans[1]
                base = route[5]
                strict += int(z['strict'][key][pick])
                flag = pick != base
                switches += int(flag)
                actual = route[4]
                if actual!=base:
                    assert actual==alt
                    grouping = (base,alt,int(prices[alt]-prices[base]))
                    groups[grouping].append((flag, err[base]-err[alt]))
                    vetoes += int(not flag)
                losses.append(err[route] + .003*(prices[route]+CHARGE)/1.e6)
                seen.append(tuple(sorted(meta['laws'][t].split('+'))) in prior_laws)
                shift = max(-.1,min(.1,err[base]-err[actual]))
                def gain(y,ref,p):
                    return (y-ref)**2-(y-p)**2
                p = scores['p']
                q, q0 = scores['q'], scores['q0']
                b, d = scores['b0'], scores['d0']
                benefit = p*b*(1.-q)
                constant = p*b*(1.-q0)
                evaluation.append([gain(max(0.,shift),constant,benefit),
                                   gain(shift,constant-p*d*q0,benefit-p*d*q)]
                                  if actual!=base else [0.,0.])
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
    summary = [switches,movable,effective,strict,*avg,avg[0]+shuffled/96,avg[0]+best/96,
               vetoes,*np.mean(evaluation,axis=0)]
    return summary, np.asarray(losses)[~np.array(seen)]


def chunk(path):
    with np.load(path,allow_pickle=False) as data:
        z = dict(data)
    series,start = map(int,path.stem.split('_'))
    assert z['seeds'].shape==(8,9)
    for k,seeds in enumerate(z['seeds']):
        assert tuple(seeds)==tuple(series+1000*(start+k)+j
                                   for j in (100,201,202,203,204,301,302,303,304))
    books = set()
    rows = [inspect(z,i,books) for i in range(len(z['seeds']))]
    return books,rows


def audit(folder,write,workers):
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_sources()
    report = json.loads((folder/'summary.json').read_text())
    stats = report['panels'][1]
    earlier = {tuple(sorted(v.library(s+1000*i+j))) for s in (10100001,10200001,10300001)
               for i in range(56) for j in (100,201,202,203,204,301,302,303,304)}
    books = set()
    lines = io.StringIO()
    table = csv.writer(lines,lineterminator='\n')
    table.writerow(['series','i','switched','movable','effective','strict_X',
                    *['loss_'+name for name in METHOD],'permuted','fixed_budget',
                    'vetoes','gain_benefit','gain_net'])
    summaries, novel = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for lib,rows in pool.map(chunk,[p for s,i,p in files(folder)]):
            books.update(lib)
            for row,cases in rows:
                i = len(summaries)
                table.writerow([SERIES[i//LIVES],i%LIVES,*row])
                summaries.append(row)
                novel.append(cases)
            print(len(summaries),'trajectories verified',flush=True)
    total = np.sum(summaries,axis=0)
    avg = np.mean(summaries,axis=0)
    assert len(summaries)==504
    for j,key in enumerate(('switched','movable','moved_effective')):
        assert total[j]==stats['effects'][key]
    assert total[3]==stats['policies']['X']['strict']
    for j,key in enumerate(METHOD):
        assert abs(avg[j+4]-stats['policies'][key]['net_pair']) < 1.e-13
    for j,key in enumerate(('permutation','fixed_budget')):
        assert abs(avg[j+15]-stats['bounds'][key]['net']) < 1.e-13
    assert total[17]==stats['effects']['vetoed']
    for j,key in enumerate(('benefit','net')):
        assert abs(avg[j+18]-report['scores'][key]['gain']['mean']) < 1.e-13
    # Reconstruct the paired intervals directly on the trajectory table.
    data = np.asarray(summaries)
    index = np.random.default_rng([20100001,992]).integers(168,size=(20000,3,168))
    index += np.arange(3)[None,:,None]*168
    def verify(gain,record):
        ci = np.percentile(gain[index].mean((1,2)),[2.5,97.5])
        means = gain.reshape(3,168).mean(1)
        np.testing.assert_allclose(ci,record['ci95'],rtol=0,atol=1.e-13)
        np.testing.assert_allclose(means,record['by_series'],rtol=0,atol=1.e-13)
        assert np.count_nonzero(means>0)==record['wins']
    for j,key in enumerate((*METHOD,'permutation')):
        if j:
            verify(data[:,4+j]-data[:,4],stats['gains'][key])
    for j,key in enumerate(('benefit','net')):
        verify(data[:,18+j],report['scores'][key]['gain'])
    print('Paired intervals and signs of series means verified from trajectory rows.')
    print('Distinct program libraries',len(books),'overlap with stage 08',len(books & earlier))
    print('All 145 152 single deployments verified at 61 graphs each, all tariffs, candidate lists, decision codes, risk scores and paired budgets checked.')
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
    p.add_argument('folder',type=Path)
    p.add_argument('--write',action='store_true')
    p.add_argument('--workers',type=int,default=3)
    args = p.parse_args()
    audit(args.folder,args.write,args.workers)
