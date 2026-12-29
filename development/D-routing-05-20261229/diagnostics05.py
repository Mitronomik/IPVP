"""Exploratory follow-up. No optimization, no changes to the registered result."""
import argparse
import json
from pathlib import Path
import numpy as np
from route5 import read, d
from score05 import match, paired_reporter, MARGIN


def evaluate(folder):
    z = read(folder)
    pair = z['kind'] == 1
    n = len(pair)
    old = z['decision'][..., 1, 1]
    sel = z['decision'][..., 1, 7]
    cost = z['cost']
    mse = z['mse']
    p = z['prob']
    table = np.broadcast_to(z['table'][:, None, None], p.shape + (4,))
    bins = np.searchsorted([.025,.10,.25], p, side='right')
    q = np.take_along_axis(table, bins[...,None], axis=-1)[...,0]
    q /= np.maximum(1., q.sum(axis=-1, keepdims=True))
    valid = d.changed(z['ids'])
    exam_y = mse[..., :1] - mse[..., 1:]
    pool_y = z['pool_feedback'][..., :1] - z['pool_feedback'][..., 1:]
    train = d.changed(z['pool_ids'])
    frequency = {}
    for key, chosen, y in (('training', train, pool_y),
                           ('training_pairs', train & (z['pool_kind']==1)[...,None], pool_y),
                           ('exam', valid, exam_y), ('pairs', valid & pair[...,None], exam_y)):
        row = dict(n=int(chosen.sum()))
        for j, name in enumerate(('better','worse')):
            event = y[chosen]*(1-2*j)>1e-10
            scores = dict(actual=float(event.mean()))
            if y is exam_y:
                for label, prob in (('raw',p), ('calibrated',q)):
                    forecast = prob[...,j][chosen]
                    scores[label] = dict(predicted=float(forecast.mean()),
                                         brier=float(np.mean((forecast-event)**2)))
            row[name] = scores
        frequency[key] = row
    values = (p * z['sizes'][:,None,None] * [1,-1]).sum(-1)
    net = np.concatenate((np.zeros(old.shape+(1,)), values), axis=-1)-.003*cost/1e6
    ids = np.sort(z['ids'])
    base = np.take_along_axis(ids, old[...,None,None], axis=-2)
    eligible = (ids!=base).any(-1)
    alt = np.where(eligible.any(-1), np.where(eligible, net, -np.inf).argmax(-1), old)
    delta = d.take(net,alt) - d.take(net,old)
    assert np.array_equal(sel, np.where(delta > MARGIN, alt, old))
    fraction, oracle, stats = match(z['kind'], cost, mse, old, alt, sel)
    changed = (sel!=old) & pair
    movable = changed & (fraction>0) & (fraction<1)
    improvement = d.take(mse,old)-d.take(mse,sel)
    stats.update(switched=int(changed.sum()), movable=int(movable.sum()),
                 effective=int((movable & (abs(improvement)>1e-10)).sum()),
                 helped=int((changed & (improvement>1e-10)).sum()),
                 harmed=int((changed & (improvement< -1e-10)).sum()))
    report = paired_reporter(n)
    def loss(pick, overhead):
        return d.take(mse,pick) + .003*(d.take(cost,pick)+overhead)/1e6
    raw = loss(sel,15062)
    shuffled = (1-fraction)*loss(old,15062)+fraction*loss(alt,15062)
    controls = dict(V=loss(old,14662), D=loss(z['decision'][...,1,2],14860),
                    C=loss(z['decision'][...,1,0],15062), permutation=shuffled)
    stats['gains'] = {key: report((control-raw)[pair]) for key,control in controls.items()}
    return dict(status='exploratory', frequency=frequency, uncalibrated=stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--write', action='store_true')
    a = p.parse_args()
    body = json.dumps(evaluate(a.folder), indent=2, allow_nan=False)+'\n'
    path = a.folder.parent/'diagnostics.json'
    if a.write:
        with path.open('x') as out:
            out.write(body)
    if body != path.read_text():
        raise ValueError('Exploratory summary mismatch')
    print('Exploratory summary verified')
