"""Recompute the eleven decisions independently and run Q and K with one search each."""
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
from route10 import verify_sources, restore, deploy, v, LIVES, SERIES, files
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
    groups = [defaultdict(list),defaultdict(list)]
    losses = []
    prior_laws = set()
    seen = []
    strict = [0,0]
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

                for code_j, (tag,a) in enumerate((('Q',3),('K',10))):
                    before = len(calls)
                    pick, alt, graph, price = deploy(book, x[:48].copy(), y[:48].copy(),
                                                     ranker, only, .003, tag)
                    assert calls[before:] == [61]
                    assert (pick, alt, price) == (plans[1,a], candidates[1], prices[pick])
                    assert np.array_equal(code(graph.keys, book), z['active'][key][pick])
                    error = np.mean((graph.predict(x[64:])-target)**2)
                    err = z['mse'][key]
                    assert error == err[pick]
                    if kind != 1:
                        continue
                    route = plans[1]
                    base = route[5]
                    strict[code_j] += int(z['strict'][key][pick])
                    actual = route[4]
                    if actual!=base:
                        assert actual==alt
                        grouping = (base,alt,int(prices[alt]-prices[base]))
                        groups[code_j][grouping].append((pick!=base, err[base]-err[alt]))
                if kind!=1:
                    continue
                losses.append(err[route] + .003*(prices[route]+CHARGE)/1.e6)
                seen.append(tuple(sorted(meta['laws'][t].split('+'))) in prior_laws)
                assert seen[-1]==z['repeated'][key]
    assert len(losses)==144 and len(calls)==864
    avg = np.mean(losses,axis=0)
    novel = np.asarray(losses)[~np.array(seen)]
    summary = [*avg,len(novel),*novel.mean(0)[[3,4,10]]]
    for code_j, index in enumerate((3,10)):
        movable = effective = switched = vetoed = changed = 0
        shuffled = best = 0.
        for block in groups[code_j].values():
            m = sum(int(s) for s, _ in block)
            switched += m
            vetoed += len(block)-m
            changed += sum(not s and abs(d)>1e-10 for s,d in block)
            if 0 < m < len(block):
                movable += m
                effective += sum(bool(s and abs(d)>1e-10) for s,d in block)
            all_gains = [d for _,d in block]
            actual = sum(d for s,d in block if s)
            shuffled += actual-m*np.mean(all_gains)
            best += actual-sum(sorted(all_gains, reverse=True)[:m])
        summary.extend([switched,movable,effective,vetoed,changed,strict[code_j],
                        avg[index]+shuffled/144,avg[index]+best/144])
    return summary


def chunk(path):
    if not __debug__:
        raise RuntimeError('Assertions required')
    with np.load(path,allow_pickle=False) as data:
        z = dict(data)
    series,start = map(int,path.stem.split('_'))
    assert z['seeds'].shape==(8,11)
    for k,seeds in enumerate(z['seeds']):
        assert tuple(seeds)==tuple(series+1000*(start+k)+j
                                   for j in (100,201,202,203,204,301,302,303,304,305,306))
    books = set()
    rows = [inspect(z,i,books) for i in range(len(z['seeds']))]
    return books,rows


def audit(folder,write,workers,follow):
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_sources()
    earlier = {tuple(sorted(v.library(s+1000*i+j))) for s in (20100001,21100001,22100001)
               for i in range(168) for j in (100,201,202,203,204,301,302,303,304)}
    books = set()
    lines = io.StringIO()
    table = csv.writer(lines,lineterminator='\n')

    table.writerow(['series','i',*['loss_'+name for name in METHOD],'fresh_count',
                    'fresh_Q','fresh_H','fresh_K',
                    *[tag+'_'+key for tag in ('Q','K') for key in
                      ('switched','movable','effective','vetoed','changed','strict','permuted','best')]])
    summaries = []
    def paths():
        import time, zipfile
        for _,_,path in files(folder):
            if follow:
                for _ in range(600):
                    if path.exists() and zipfile.is_zipfile(path):
                        break
                    time.sleep(.5)
            yield path
    pending = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for path in paths():
            pending.append(pool.submit(chunk,path))
            if len(pending)>workers:
                lib,rows = pending[-workers-1].result()
                print(len(pending)-workers,'blocks checked',flush=True)
        for job in pending:
            lib,rows = job.result()
            books.update(lib)
            for row in rows:
                i = len(summaries)
                table.writerow([SERIES[i//LIVES],i%LIVES,*row])
                summaries.append(row)
    if follow:
        import time
        for _ in range(300):
            if (folder/'summary.json').exists():
                time.sleep(.5)
                break
            time.sleep(.5)
    stats = json.loads((folder/'summary.json').read_text())['panels'][1]
    total = np.sum(summaries,axis=0)
    avg = np.mean(summaries,axis=0)
    assert len(summaries)==432
    assert total[11]==stats['fresh_pairs']
    for j,key in enumerate(METHOD):
        assert abs(avg[j]-stats['policies'][key]['net_pair']) < 1.e-13
    # Reconstruct the paired intervals directly on the trajectory table.
    data = np.asarray(summaries)
    index = np.random.default_rng([30100001,1002]).integers(144,size=(20000,3,144))
    index += np.arange(3)[None,:,None]*144
    def verify(gain,record):
        ci = np.percentile(gain[index].mean((1,2)),[2.5,97.5])
        means = gain.reshape(3,144).mean(1)
        np.testing.assert_allclose(ci,record['ci95'],rtol=0,atol=1.e-13)
        np.testing.assert_allclose(means,record['by_series'],rtol=0,atol=1.e-13)
        assert np.count_nonzero(means>0)==record['wins']
    for name,i,j in (('Q_H',12,13),('K_H',14,13),('Q_K',12,14)):
        verify(data[:,j]-data[:,i],stats['fresh'][name])
    for tag,a,off in (('Q',3,15),('K',10,23)):
        results = stats[tag]
        for j,key in enumerate(('switched','movable','moved_effective','vetoed','vetoed_effective')):
            assert total[off+j]==results['effects'][key]
        assert total[off+5]==stats['policies'][tag]['strict']
        for j,key in enumerate(METHOD):
            if j!=a:
                verify(data[:,j]-data[:,a],results['gains'][key])
        verify(data[:,off+6]-data[:,a],results['gains']['permutation'])
        verify(data[:,a]-data[:,off+7],results['gains']['oracle_margin'])
    print('Paired intervals and signs of series means verified from trajectory rows.')
    print('Distinct program libraries',len(books),'overlap with stage 09',len(books & earlier))
    print('Both Q and K verified on 186 624 windows each, exactly 61 graphs per search.')
    print('All tariffs, candidate lists, decision codes, risk scores and paired budgets checked.')
    print('Verified novel unordered pairs',int(total[11]),'of 62208.')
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
    p.add_argument('--follow',action='store_true')
    args = p.parse_args()
    audit(args.folder,args.write,args.workers,args.follow)
