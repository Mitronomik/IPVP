"""D-routing-01. Seeds reproduce all observations and scoring panels."""
import argparse
import hashlib
from itertools import islice
from pathlib import Path

import numpy as np
from routing import Switch, Window, Ranker, context, pick, paired_feedback, rng
from routing import propose, suggestions
from world20 import TRAIN, TEST, stream
from agent19 import draw_word
from run20 import code, stack
from analysis import summarize

SERIES = (3100001, 3200001, 3300001)


def library(seed):
    r = rng(seed, 701)
    words = []
    for length, count in [(2, 4), (3, 8), (4, 6), (5, 6)]:
        for _ in range(count):
            w = draw_word(r, length)
            while w in words:
                w = draw_word(r, length)
            words.append(w)
    assert len(set(words)) == 24
    return words


def train_joint(seed, words, observations):
    net = Ranker(seed)
    log = []
    for t, (x, y) in enumerate(observations):
        w = Window(words, x[:48], y[:48])
        leader, f = context(w)
        r = rng(seed, 511, t)
        probe = r.random() < 0.25
        menu = pick(leader, r.random(len(words)) if probe else net.scores(f))
        gains = paired_feedback(w, menu, x[48:], y[48:])
        net.update(f[menu[1:]], gains)
        log.append(dict(j_ids=np.int16(menu), gains=gains, exploration=probe))
    return net, stack(log)


def train_gate(seed, words, ranker, observations):
    log = []
    for t, (x, y) in enumerate(observations):
        w = Window(words, x[:48], y[:48])
        menus, vec = suggestions(w, ranker)
        loss, cost = [], []
        for ids in menus:
            g, _, _, c = w.search(ids.tolist())
            loss.append(np.mean((g.predict(x[48:]) - y[48:]) ** 2))
            cost.append(c)
        log.append(dict(f=vec, feedback=loss, g_ids=menus, train_cost=np.int32(cost),
                        perm=rng(seed, 703, t).permutation(3).astype(np.int8)))
    gate = Switch(seed)
    z = stack(log)
    gate.fit(z.pop('f'), z['feedback'], z['perm'])
    return gate, z


def panel(w, ids, truth, x_test, target):
    """Offline counterfactual evaluator. No feedback to either controller."""
    g, _, _, cost = w.search(ids.tolist())

    def loss(model):
        return np.mean((model.predict(x_test) - target)**2)

    mse = loss(g)
    best = min([loss(w.fit(()))] +
               [loss(w.fit(((i, j),))) for i in ids for j in range(4)])
    both = bool(truth) and all(k in [w.words[j] for j in ids] for k, _ in truth)
    strict = len(truth) == 2 and set(g.keys) == set(truth) and best - mse >= 0.02
    return dict(mse=mse, both=both, strict=strict, best=best, cost=np.int32(cost),
                active=code(g.keys, w.words), modules=np.int8(len(g.keys)))


def raw_stream(seed, words, phase, audit):
    """Archive recipe: generators, libraries, seeds, true keys and data SHA-256."""
    h = hashlib.sha256()
    start, stop = (0, TRAIN) if phase < 2 else (TRAIN, TRAIN + TEST)
    rows = list(islice(stream(seed, words), start, stop))
    for _, _, x, y, target in rows:
        for a in (x, y, target):
            h.update(np.asarray(a, dtype='<f8').tobytes())
    audit[f'hash{phase}'] = h.hexdigest()
    audit[f'kind{phase}'] = np.int8([r[0] for r in rows])
    audit[f'truth{phase}'] = np.stack([code(r[1], words) for r in rows])
    audit[f'laws{phase}'] = np.array(['+'.join(k for k, _ in r[1]) for r in rows], dtype='U11')
    return rows


def life(s, i):
    seeds = [s + offset + i for offset in (100, 200, 300)]
    books = [library(seed) for seed in seeds]
    audit = dict(seeds=seeds, books=np.array(books))
    train1, train2, exam = [raw_stream(seed, words, j, audit)
                            for j, (seed, words) in enumerate(zip(seeds, books))]
    net, jtrace = train_joint(seeds[0], books[0], ((x[:64], y) for _, _, x, y, _ in train1))
    gate, gtrace = train_gate(seeds[1], books[1], net,
                              ((x[:64], y) for _, _, x, y, _ in train2))
    records = []
    for _, truth, x, y, target in exam:
        w = Window(books[2], x[:48], y[:48])
        menus, scores = propose(w, net, gate)
        chosen = scores.argmin(1).astype(np.int8)
        # The panel below scores all three pre-committed alternatives.
        details = stack([panel(w, ids, truth, x[64:], target) for ids in menus])
        records.append(dict(ids=menus, scores=scores, chosen=chosen, **details))
    z = stack(records)
    assigned = rng(seeds[2], 705).permutation(z['chosen'][:, 0])
    return dict(**audit, **jtrace, **gtrace, **z, ranked=net.w, center=gate.center,
                scale=gate.scale, weights=gate.weights, frequency=assigned,
                prefixes=np.int16(len(w.cache)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise ValueError('Run without -O')
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    for s in SERIES:
        z = stack([life(s, i) for i in range(10)])
        path = args.folder / f'{s}.npz'
        if args.verify:
            with np.load(path, allow_pickle=False) as saved:
                assert set(saved.files) == set(z)
                for k, value in z.items():
                    np.testing.assert_array_equal(value, saved[k], strict=True, err_msg=k)
        else:
            with path.open('xb') as f:
                np.savez_compressed(f, **z)
        print(s, len(z), 'arrays', flush=True)
    summarize(args.folder, SERIES, args.verify)


if __name__ == '__main__':
    main()
