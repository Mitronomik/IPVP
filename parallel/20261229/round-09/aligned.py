"""Exploratory paired contrast at the same hidden change S in single and triple.
Chosen after the main run. No selection, retraining or change to a registered test.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from recheck import t13, accepted


def aligned(root):
    rows = defaultdict(list)
    for seed in range(890901,890914):
        with np.load(Path(root)/'results'/f'events_{seed}.npz',allow_pickle=False) as z:
            times, start, paid = z['times'], z['start'], z['buy'].astype(bool)
            L, truth, conf = z['L'], z['phase'], z['confidence']
            A, B, actions = z['A'], z['B'], z['action']
        assert np.all(np.diff(times,axis=1)>=28)
        dt = np.arange(192)-times[:,1:2]
        windows = {'prior':(-12,0),'early':(0,12),'late':(16,28)}
        for tag,(lo,hi) in windows.items():
            group = (dt>=lo)&(dt<hi)
            measured = group&paid
            assert group.sum()==64*(hi-lo) and measured.sum()==32*(hi-lo)
            for i,world in enumerate(('strong','weak','null')):
                by_mode = {}
                for j,mode in enumerate(('single','triple')):
                    # The true physical address is reversed in triple at these matched times.
                    current = start[:,None] ^ (dt>=0) ^ j
                    d = {}
                    for a,label in ((0,'full'),(2,'balanced')):
                        use_A = actions[i,1+j,a]==current
                        hit = accepted(L,truth,np.where(use_A,A[i],B[i]),conf,paid)
                        d[label+'_A'] = use_A[measured].mean()
                        d[label+'_accuracy'] = hit[group].mean()
                    d['gap'] = d['full_accuracy']-d['balanced_accuracy']
                    by_mode[mode] = d
                by_mode['triple_minus_single'] = {
                    k:by_mode['triple'][k]-v for k,v in by_mode['single'].items()}
                for mode,metrics in by_mode.items():
                    for name,v in metrics.items():
                        rows[world,tag,mode,name].append(v)
    out = {}
    for (world,tag,mode,name),v in rows.items():
        out.setdefault(world,{}).setdefault(tag,{}).setdefault(mode,{})[name] = t13(v)
    return out


if __name__ == '__main__':
    print(json.dumps(aligned(sys.argv[1]),indent=2,allow_nan=False))
