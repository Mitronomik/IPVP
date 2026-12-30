"""Generate and score all paired D-routing-02 trajectories."""
from itertools import islice
from pathlib import Path
from hashlib import sha256
import argparse
import numpy as np
from acquire import (DEV, FIRST, Switch, Window, rng, suggestions,
                     inspect_window, select, query)
from trial_route import library, panel, train_joint
from world20 import TRAIN, TEST, stream
from run20 import code, stack
from score_acquire import SERIES, LIVES, BLOCK, summarize


def check_sources():
    for source, base in [(FIRST/'sources.sha256', DEV),
                         (Path(__file__).with_name('sources.sha256'), FIRST)]:
        for line in source.read_text().splitlines():
            h, name = line.split('  ')
            assert sha256((base/name).read_bytes()).hexdigest() == h, name


def world(seed, words, test=False):
    a, b = (TRAIN, TRAIN+TEST) if test else (0, TRAIN)
    rows = list(islice(stream(int(seed), words), a, b))
    h = sha256()
    for _, _, x, y, target in rows:
        for v in (x,y,target):
            h.update(np.asarray(v, dtype='<f8').tobytes())
    recipe = dict(kind=np.int8([r[0] for r in rows]),
                  truth=np.stack([code(r[1], words) for r in rows]),
                  laws=np.array(['+'.join(k for k,_ in r[1]) for r in rows], dtype='U11'),
                  hash=h.hexdigest())
    return rows, recipe


def preview(seed, words, ranker, visible):
    snapshots = [inspect_window(words, ranker, x, y) for x,y in visible]
    graphs, vec, raw = zip(*snapshots)
    info = stack(raw)
    info['request'] = select(info['delta'], seed)
    return graphs, np.stack(vec), info


def pool(seed, words, ranker):
    rows, recipe = world(seed, words)
    # The entire request list is sealed before the first holdout is read.
    views = [(x[:48].copy(), y[:48].copy()) for _,_,x,y,_ in rows]
    graphs, vec, log = preview(seed, words, ranker, views)
    ids = log['request']
    loss = []
    for selection in ids:
        group = []
        for j in selection:
            x, y = rows[j][2:4]
            group.append(query(graphs[j], (x[48:64].copy(), y[48:64].copy())))
        loss.append(group)
    perm = np.array([[rng(seed, 812, int(j)).permutation(3) for j in selection]
                     for selection in ids], dtype=np.int8)
    return vec[ids], dict(**recipe, **log, feedback=np.array(loss), perm=perm)


def exam(seed, words, ranker, active, uniform):
    rows, recipe = world(seed, words, test=True)
    records = []
    for _, truth, x, y, target in rows:
        w = Window(words, x[:48].copy(), y[:48].copy())
        menus, v = suggestions(w, ranker)
        scores = np.stack([*active.predict(v), uniform.predict(v)[0]])  # A, shuffled, U
        choice = scores.argmin(1).astype(np.int8)
        # Counterfactual panel uses hidden labels only after committing choices.
        cache = {}
        for ids in menus:
            if tuple(ids) not in cache:
                cache[tuple(ids)] = panel(w, ids, truth, x[64:], target)
        details = stack([cache[tuple(ids)] for ids in menus])
        records.append(dict(ids=menus, scores=scores, choice=choice, **details))
    z = stack(records)
    return dict(**recipe, **z, frequency=rng(seed, 813).permutation(z['choice'][:,0]))


def life(s, i):
    seeds = [s + 1000*i + k for k in (100,201,202,203,204,301,302,303)]
    books = [library(k) for k in seeds]
    rows, recipe = world(seeds[0], books[0])
    ranker, initial = train_joint(seeds[0], books[0],
                                  ((x[:64],y) for _,_,x,y,_ in rows))
    vecs, logs = zip(*(pool(seeds[j], books[j], ranker) for j in range(1,5)))
    train = stack(logs)
    nets = []
    for j in (0,1):
        gate = Switch(seeds[1])
        gate.fit(np.concatenate([v[j] for v in vecs]),
                 np.concatenate(train['feedback'][:,j]),
                 np.concatenate(train['perm'][:,j]))
        nets.append(gate)
    fixed = stack([dict(center=g.center, scale=g.scale, weights=g.weights) for g in nets])
    tests = stack([exam(seeds[j],books[j],ranker,*nets) for j in range(5,8)])
    return dict(seeds=seeds, books=np.array(books), joint_weights=ranker.w,
                **fixed, **initial, **{'joint_'+k:v for k,v in recipe.items()},
                **{'pool_'+k:v for k,v in train.items()}, **tests)


def run(folder, verify):
    if not __debug__:
        raise ValueError('Do not disable assertions.')
    check_sources()
    if not verify:
        folder.mkdir(exist_ok=False)
    for s in SERIES:
        for start in range(0, LIVES, BLOCK):
            z = stack([life(s,i) for i in range(start,start+BLOCK)])
            path = folder / f'{s}_{start:02d}.npz'
            if verify:
                with np.load(path,allow_pickle=False) as saved:
                    assert set(z) == set(saved.files)
                    for k,v in z.items():
                        np.testing.assert_array_equal(v,saved[k],strict=True,err_msg=k)
            else:
                with path.open('xb') as f:
                    np.savez_compressed(f, **z)
            print(s, start, len(z), 'arrays', flush=True)
    summarize(folder, verify)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a = p.parse_args()
    run(a.folder, a.verify)
