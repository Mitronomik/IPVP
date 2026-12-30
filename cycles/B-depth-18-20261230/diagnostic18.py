"""Descriptive decomposition only. Never read by the analysis or the verdict."""
from pathlib import Path
import json
import sys
import numpy as np


def describe(delta, score, pick, plateau, mask, total):
    gap = delta[mask]
    forecast = score[mask]
    useful = gap > 0
    opportunity = float(gap[useful].sum() / total)
    rank = None
    if useful.any() and (~useful).any():
        pair = forecast[useful, None] - forecast[~useful]
        rank = float(((pair > 0).sum()+.5*(pair == 0).sum())/pair.size)

    def evaluate(chosen):
        a = chosen[mask]
        captured = float(gap[a & useful].sum()/total)
        cost = float(-gap[a & ~useful].sum()/total)
        missed = float(gap[~a & useful].sum()/total)
        net = float(gap[a].sum()/total)
        assert abs(net - (captured-cost)) < 1.e-12
        assert abs(opportunity - (captured+missed)) < 1.e-12
        return dict(n_taken=int(a.sum()), hits=int((a & useful).sum()),
                    missed_count=int((~a & useful).sum()), false_count=int((a & ~useful).sum()),
                    captured=captured, cost=cost, missed=missed,
                    regret=cost+missed, vs_F=net)
    predicted = evaluate(pick)
    simple = evaluate(plateau)
    return dict(n=int(mask.sum()), useful=int(useful.sum()), opportunity=opportunity,
                ranking_auc=rank, predicted=predicted, plateau=simple,
                vs_plateau=predicted['vs_F']-simple['vs_F'])


def auxiliary(life, depth, part):
    with np.load(life/f'{part}.npz', allow_pickle=False) as z:
        log = z['log'][:,z['modes'].tolist().index('full')]
        ids = z['seeds']
    with np.load(depth/f'effects_{part}.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(ids, z['ids'])
        np.testing.assert_array_equal(log[...,2], z['width'])
        width, valid, pick, gap, scores = (z[k] for k in ('width','available','grow','growth','scores'))
        np.testing.assert_array_equal(pick, valid & (log[...,4] == 1))
        vs_F = z['vs_F']
    forecast = scores[...,1]-scores[...,0]
    plateau = valid & (np.arange(4)[None,:] > 0) & (log[...,9] < .001)
    groups = {'all':valid,'width3':width == 3,'width6':width == 6}
    result = {}
    for name,effect in [('first',gap[...,0]),('full',gap.mean(-1)),('late',gap[...,2:].mean(-1))]:
        rows = {k:describe(effect,forecast,pick,plateau,mask,valid.size) for k,mask in groups.items()}
        for rule in ('predicted','plateau'):
            for key, value in rows['all'][rule].items():
                assert abs(value - rows['width3'][rule][key] - rows['width6'][rule][key]) < 1.e-12
        result[name] = rows
    assert abs(result['full']['all']['predicted']['vs_F'] - vs_F.mean()) < 1.e-12
    return result


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit('python3 -B diagnostic18.py LIFE_RESULTS DEPTH_RESULTS')
    print(json.dumps({k: auxiliary(Path(sys.argv[1]),Path(sys.argv[2]),k)
                      for k in ('test','confirm')}, indent=2, allow_nan=False))
