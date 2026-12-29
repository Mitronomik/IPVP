"""Recompute the sixteen decisions and run A with one 61-graph search."""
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
from route11 import verify_sources, restore, deploy, v, LIVES, SERIES, files
from run20 import code

METHOD = ('A','noP','noQ','noM','P','Q','M','static','H','V','U','R','J','S','Q10','K10')
CHARGE = np.array([15562]*8+[15259,14662,15062,0,12288,12288,15361,15360])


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
    fee = .003*costs/1.e6
    base = int(np.argmax(old-fee))
    ids_alt = [i for i in range(3) if sets[i]!=sets[base]]
    def pick(values):
        j = max(ids_alt,key=values.__getitem__) if ids_alt else base
        return j, j if values[j]-values[base]>.00025 else base
    cand,h_choice = pick(benefit[base]-fee)
    _,uncal = pick(u-fee)
    a = h_choice
    if a==base:
        p,q,d,b,p0,q0,d0,b0 = [0.]*8
    else:
        j = pair.index(tuple(sorted((base,a))))
        rev = int(a<base)
        p,p0 = change[j],model.frequency[j]
        q,q0 = np.clip(np.dot(model.sign[:,j],h),0.,1.),model.sign_mean[j]
        if rev:
            q,q0 = 1.-q,1.-q0
        d0,b0 = model.size_mean[j,[rev,1-rev]]
        d,b = np.clip(np.dot(h,model.severity[:,j]),0.,.1)[[rev,1-rev]]
    scores = dict(p=p,q=q,d=d,b=b,p0=p0,q0=q0,d0=d0,b0=b0)
    plans = []
    for mode in ('PQM','QM','PM','PQ','P','Q','M',''):
        flag = p if 'P' in mode else p0
        sign = q if 'Q' in mode else q0
        up,down = (b,d) if 'M' in mode else (b0,d0)
        expected = flag*((1.-sign)*up-sign*down)
        plans.append(a if expected-(fee[a]-fee[base])>.00025 else base)
    plans.extend([a,base,uncal,0,1,2,base if min(1.,p+p)*q*d0>.002 else a,
                  base if p*q*d0>.002 else a])
    return np.array(plans),cand,scores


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
    score = np.zeros(3)
    eligible = 0
    better = worse = 0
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
                pick, graph, price = deploy(book,x[:48].copy(),y[:48].copy(),ranker,only)
                assert calls[before:]==[61]
                assert (pick,price)==(plans[0],prices[pick])
                assert np.array_equal(code(graph.keys,book),z['active'][key][pick])
                err = z['mse'][key]
                assert np.mean((graph.predict(x[64:])-target)**2)==err[pick]
                if kind!=1:
                    continue
                chosen,base = plans[8:10]
                if chosen!=base:
                    assert chosen==candidates
                    eligible += 1
                    gain = err[base]-err[chosen]
                    groups[base,chosen,int(prices[chosen]-prices[base])].append((pick!=base,gain))
                    changed = abs(gain)>1.e-10
                    harm = gain < -1.e-10
                    better += int(gain>1.e-10)
                    worse += int(harm)
                    def difference(tag,y):
                        return (scores[tag+'0']-y)**2 - (scores[tag]-y)**2
                    score[0] += difference('p',float(changed))
                    if changed:
                        score[1] += difference('q',float(harm))
                        score[2] += difference('d' if harm else 'b',min(abs(gain),.1))
                losses.append(err[plans]+.003*(prices[plans]+CHARGE)/1.e6)
                seen.append(tuple(sorted(meta['laws'][t].split('+'))) in prior_laws)
                assert seen[-1]==z['repeated'][key]
    assert len(losses)==96 and len(calls)==288
    avg = np.mean(losses,axis=0)
    novel = np.asarray(losses)[~np.array(seen)]
    movable = effective = 0
    shuffled = 0.
    for block in groups.values():
        m = sum(int(t) for t,_ in block)
        if 0 < m < len(block):
            movable += m
            effective += sum(bool(t and abs(g)>1e-10) for t,g in block)
        shuffled += sum(g for t,g in block if t)-m*np.mean([g for _,g in block])
    return [*avg,len(novel),*novel.mean(0),eligible,better,worse,*score/96,movable,effective,
            shuffled/96]


def chunk(path):
    if not __debug__:
        raise RuntimeError('Assertions required')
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


def audit(folder,write,workers,follow):
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_sources()
    earlier = {tuple(sorted(v.library(s+1000*i+j))) for s in (30100001,31100001,32100001)
               for i in range(144) for j in (100,201,202,203,204,301,302,303,304,305,306)}
    books = set()
    lines = io.StringIO()
    table = csv.writer(lines,lineterminator='\n')

    table.writerow(['series','i',*['loss_'+name for name in METHOD],'fresh_count',
                    *['fresh_'+name for name in METHOD],'allowed','better','worse',
                    'P_gain','Q_gain','M_gain','movable','moved_effective','permutation_gain'])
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
    stats = json.loads((folder/'summary.json').read_text())
    total = np.sum(summaries,axis=0)
    avg = np.mean(summaries,axis=0)
    assert len(summaries)==336
    assert total[16]==stats['fresh_pairs']
    for j,key in enumerate(METHOD):
        assert abs(avg[j]-stats['policies'][key]['net_pair']) < 1.e-13
    # Reconstruct the paired intervals directly on the trajectory table.
    data = np.asarray(summaries)
    index = np.random.default_rng([40100001,1102]).integers(112,size=(20000,3,112))
    index += np.arange(3)[None,:,None]*112
    def verify(gain,record):
        ci = np.percentile(gain[index].mean((1,2)),[2.5,97.5,2.5/3,100.-2.5/3])
        means = gain.reshape(3,112).mean(1)
        np.testing.assert_allclose(ci,record['ci95']+record['corrected'],rtol=0,atol=1.e-13)
        np.testing.assert_allclose(means,record['by_series'],rtol=0,atol=1.e-13)
        assert np.count_nonzero(means>0)==record['wins']
    assert total[33]==sum(stats['outcomes'].values())
    assert total[34]==stats['outcomes']['better'] and total[35]==stats['outcomes']['worse']
    for j,key in enumerate(('P','Q','M')):
        verify(data[:,36+j],stats['scores'][key]['gain'])
    for j,key in enumerate(METHOD[1:],1):
        verify(data[:,j]-data[:,0],stats['gains'][key])
        verify(data[:,17+j]-data[:,17],stats['fresh'][key])
    for j,key in enumerate(('movable','moved_effective')):
        assert total[39+j]==stats['effects']['permutation'][key]
    verify(data[:,41],stats['gains']['permutation'])
    print('All blocks checked',len(pending),'trajectory rows verified',len(summaries))
    print('Unadjusted and corrected intervals, including novel pairs, verified from trajectory rows.')
    print('Distinct program libraries',len(books),'overlap with stage 10',len(books & earlier))
    print('A verified in 96 768 windows, exactly 61 graphs per search.')
    print('All candidate lists, decision codes, forecasts and matched budgets checked.')
    print('Verified novel unordered pairs',int(total[16]),'of 32256.')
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
