"""Post-hoc crossover, replacing the wrong-answer mechanism in one arm at a time."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

import time7 as m


def post(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, archive = [], {}
    for previous,seed in zip(m.old.SEEDS,m.SEEDS):
        with np.load(root/f'events_{seed}.npz', allow_pickle=False) as z:
            d = dict(z)
        with np.load(m.SIX/'results'/f'weights_{previous}.npz',allow_pickle=False) as z:
            net = m.restore(z, 'select')
        # Indices tell whether the incorrect answer of I and C respectively
        # follows the original mechanism (1) or can never match L (0).
        combo = dict(d, I=d['I'][[0,1,1]], C=d['C'][[1,0,1]])
        a = m.roll(combo, 'frozen', net)
        np.testing.assert_array_equal(a[2],d['action'][1,:,0])
        archive[str(seed)] = a[:2]
        row = dict(seed=seed)
        paid = d['buy']
        truth = d['phase']
        L = d['L']
        for k in ('I','C'):
            tip = d[k][0]
            row[k+'_fix'] = (tip == truth)[paid & (L != truth)].mean()
            row[k+'_miss_given_L_right'] = (tip != truth)[paid & (L == truth)].mean()
            row[k+'_joint_errors'] = int(((tip != truth) & paid & (L != truth)).sum())
            row[k+'_copies'] = int(((d[k][1] == L) & paid & (L != truth)).sum())
            row[k+'_clean_clash'] = (tip != L)[paid].mean()
            row[k+'_old_clash'] = (d[k][1] != L)[paid].mean()
        role = m.old.address(d,True)
        exact = np.mean([(m.answers(d,d[k][0]) == truth).mean() for k in ('I','C')])-.075
        for idx,act in [('00',d['action'][0,1,0]),('01',a[0,1]),('10',a[1,1]),('11',d['action'][1,1,0])]:
            i,j = map(int,idx)
            choose = act == role
            advice = np.where(choose,d['I'][i],d['C'][j])
            correct = m.answers(d,advice) == truth
            row['reward_'+idx] = correct.mean()-.075
            row['gain_'+idx] = row['reward_'+idx]-exact
            row['late_'+idx] = choose[:,144:][paid[:,144:]].mean()
        for x,y in [('11','00'),('11','01'),('11','10'),('10','00'),('01','00')]:
            row['diff_'+x+'_'+y] = row['reward_'+x]-row['reward_'+y]
        rows.append(row)
    est = {k:m.old.estimate([r[k] for r in rows]) for k in rows[0] if k!='seed'}
    totals = {k:sum(r[k] for r in rows) for k in rows[0] if k.endswith(('_joint_errors','_copies'))}
    return archive,dict(estimates=est,totals=totals,lines=rows)


if __name__ == '__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 post.py RESULTS OUTPUT_PREFIX')
    arrays, data = post(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    with out.with_suffix('.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    with out.with_suffix('.json').open('x') as f:
        print(json.dumps(data, allow_nan=False, indent=2),file=f)
