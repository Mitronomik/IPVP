"""Exploratory stage replacements and decision margins on frozen held-out cases."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

import depth8 as d


def ci(z):
    x = np.asarray(z)
    assert x.shape==(13,)
    h = x.std(ddof=1)*2.178813/np.sqrt(13)
    return [x.mean(), x.mean()-h, x.mean()+h]


def inspect(root, seed):
    with np.load(root/f'line{seed}.npz',allow_pickle=False) as z:
        x,y,k,p,a = [z['held_'+s] for s in ('x','y','offer','p','choices')]
        models = {n:d.d6.restore(z,n+'_',4) for n in ('weighted','full','flat','direct')}
        models['teacher'] = d.d6.teacher(seed-3000)[0]
    idx = np.arange(len(y))
    all_margins = {name:[[],[]] for name in models}
    eligible = []
    outs = {}
    row = {}
    for j,t in enumerate(d.T):
        u = d.d5.value(p,y,t)
        # Compare stops at the same states. At stage two fix the teacher's
        # first purchase. Exclude cases in which the teacher never bought.
        f = d.d5.before(x,p[:,0],k,t)
        proposal,paid,_ = d.d5.first_choice(models['teacher'][0],x,p[:,0],k,t)
        g = d.d5.after(f,p[:,0],proposal,p[idx,proposal])
        eligible.append(paid.astype(bool))
        for name,(first,second) in models.items():
            all_margins[name][0].append(first(f).numpy().max(1))
            all_margins[name][1].append(second(g).numpy().ravel())
        for system in ('teacher','full','flat'):
            for first in ('weighted',system):
                for second in ('weighted',system):
                    if (first,second) in outs and len(outs[first,second])>j:
                        continue
                    decisions,_ = d.d5.choose(models[first][0],models[second][1],x,p,k,t)
                    final = decisions[:,0]
                    if first==second:
                        np.testing.assert_array_equal(final,a[:,j,d.ARMS.index(first)])
                    outs.setdefault((first,second),[]).append(u[idx,final])
    eligible = np.concatenate(eligible)
    for j,stage in enumerate(('first','second')):
        use = np.ones_like(eligible) if j==0 else eligible
        teacher = np.concatenate(all_margins['teacher'][j])
        for label,subset in [('near',(abs(teacher)<=.03)&(teacher!=0)),('other',(abs(teacher)>.03))]:
            mask = use & subset
            base = stage+'_'+label
            row[base+'_n'] = int(mask.sum())
            for name in ('weighted','full','flat','direct'):
                z = np.concatenate(all_margins[name][j])
                wrong = (z[mask]>0)!=(teacher[mask]>0)
                row[base+'_error_'+name] = float(wrong.mean())
                row[base+'_regret_'+name] = float((wrong*abs(teacher[mask])).mean())
    means = {k:np.mean(v) for k,v in outs.items()}
    for alt in ('teacher','full','flat'):
        w = 'weighted'
        gap = means[w,w]-means[alt,alt]
        first = means[w,alt]-means[alt,alt]
        second = means[alt,w]-means[alt,alt]
        interaction = gap-first-second
        row.update({alt+'_total':gap, alt+'_first_only':first, alt+'_second_only':second,
                    alt+'_interaction':interaction, alt+'_first_average':first+.5*interaction,
                    alt+'_second_average':second+.5*interaction})
    row['flat_vs_full'] = means['flat','flat']-means['full','full']
    for stage in ('first','second'):
        for prefix in ('error','regret'):
            key = stage+'_near_'+prefix
            row[key+'_saved'] = row[key+'_full']-row[key+'_weighted']
    return row


if __name__ == '__main__':
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit('python3 diagnostic.py results')
    d.d5.prev.setup()
    with torch.no_grad():
        rows = [inspect(Path(sys.argv[1]),s) for s in d.SEEDS]
    estimates = {k:ci([r[k] for r in rows]) for k in rows[0]}
    print(json.dumps(dict(estimates=estimates,lines=[dict(seed=s,**r) for s,r in zip(d.SEEDS,rows)]),
                     indent=2,allow_nan=False))
