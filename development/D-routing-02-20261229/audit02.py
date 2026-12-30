"""Diagnostic audit only. Independently re-run isolated routes for both policies."""
from pathlib import Path
import argparse
from unittest.mock import patch
import csv
import gzip
import io
import numpy as np
from acquire import TOL, restore, rng, Window
from run_acquire import world, code, library, check_sources
from routing import deploy
from score_acquire import KINDS, SERIES, LIVES, read, summarize


def run(folder, write=False):
    if not __debug__:
        raise ValueError('Run without -O')
    check_sources()
    summarize(folder,True)
    data = read(folder)
    n = len(data['seeds'])
    assert len({tuple(sorted(x)) for x in data['books'].reshape(-1,24)}) == n*8
    print(n*8, 'different unordered libraries')
    print('number of arrays per block',len(data))
    cache = io.StringIO()
    table = csv.writer(cache,lineterminator='\n')
    table.writerow(['series','i','exam_seed','task','kind','law','A','U',
                    'shuffled','frequency','R_mse','J_mse','S_mse',
                    'R_strict','J_strict','S_strict'])
    scores = Window.scores
    calls = []

    def measured(w, choices):
        calls.append(len(choices))
        return scores(w, choices)

    for i, seeds in enumerate(data['seeds']):
        s = SERIES[i//LIVES]
        gates = [restore(data,i,j) for j in (0,1)]
        for col,seed in enumerate(seeds):
            seed = int(seed)
            book = library(seed)
            assert book==data['books'][i,col].tolist()
            if col<5:
                if col==0:
                    continue
                q = (i,col-1)
                a,u = data['pool_request'][q]
                order = rng(seed,811).permutation(120)
                delta = data['pool_delta'][q]
                expected = sorted(order,key=lambda t: -delta[t] if delta[t]>TOL else 0)
                assert a.tolist()==sorted(expected[:30])
                assert u.tolist()==sorted(order[:30])
                for t in set(a)&set(u):
                    np.testing.assert_array_equal(
                        data['pool_feedback'][q][0,list(a).index(t)],
                        data['pool_feedback'][q][1,list(u).index(t)])
                continue
            e = col-5
            rows, recipe = world(seed,book,True)
            assert recipe['hash']==data['hash'][i,e]
            with patch.object(Window,'scores',measured):
                for t,(kind,truth,x,y,target) in enumerate(rows):
                    k = (i,e,t)
                    a, sh, u = data['choice'][k]
                    for gate,answer in zip(gates,(a,u)):
                        start = len(calls)
                        g,r,c = deploy(book,x[:48].copy(),y[:48].copy(),*gate)
                        assert calls[start:]==[61]
                        assert r==answer and c==data['cost'][k][r]
                        err = np.mean((g.predict(x[64:])-target)**2)
                        assert err==data['mse'][k][r]
                        np.testing.assert_array_equal(code(g.keys,book),data['active'][k][r])
                        strict = len(truth)==2 and set(g.keys)==set(truth) and (
                            data['best'][k][r]-err>=.02)
                        assert strict==data['strict'][k][r]
                    table.writerow([s,i%LIVES,seed,t,KINDS[kind],data['laws'][k],
                                    *['RJS'[j] for j in (a,u,sh,data['frequency'][k])],
                                    *data['mse'][k],*map(int,data['strict'][k])])
    print(n*4,'pools checked for quota, eligibility, shared feedback')
    print(len(calls),'isolated calls for A and U, 61 graphs per call')
    print('mse, chosen model, strict outcome, route and cost matched')
    print('observed different route MSE on pairs',np.sum(
        (np.ptp(data['mse'],axis=-1)>TOL)&(data['kind']==1)))
    dest = folder.parent/'tasks.csv.gz'
    payload = cache.getvalue().encode('utf-8')
    if write:
        with dest.open('xb') as f:
            f.write(gzip.compress(payload,mtime=0))
    assert gzip.decompress(dest.read_bytes())==payload
    print('tasks.csv.gz checked')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--write',action='store_true')
    a = p.parse_args()
    run(a.folder,a.write)
