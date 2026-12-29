"""Post hoc. Attribute the paired reward gap to disjoint periods of each trajectory."""
import json
from pathlib import Path
import sys
import numpy as np
from recheck import t13, accepted, estimates, balanced_rule


def calculate(folder):
    lines = []
    for seed in range(880801,880814):
        with np.load(Path(folder)/'results'/f'events_{seed}.npz', allow_pickle=False) as z:
            dt = np.arange(192)-z['S'][:,None]
            paid = z['buy'].astype(bool)
            L,truth,conf = (z[k] for k in ('L','phase','confidence'))
            A,B = z['A'][0],z['B'][0]
            net = z['action'][0,1,0]
            role = z['start'][:,None] ^ (dt>=0)
            rule = balanced_rule(A,B,role,truth,conf,paid,z['coin'])
        def outcome(address):
            return accepted(L,truth,np.where(address==role,A,B),conf,paid).astype(int)
        diff = outcome(net)-outcome(rule)
        assert not diff[~paid].any()
        groups = dict(before=dt<0, first16=(dt>=0)&(dt<16), next16=(dt>=16)&(dt<32), rest=dt>=32)
        assert (sum(groups.values())==1).all()
        entry = dict(overall=diff.mean())
        for label,mask in groups.items():
            entry[label+'_rate'] = diff[mask & paid].mean()
            entry[label+'_contribution'] = (diff*mask).mean()
            entry[label+'_answers'] = int(diff[mask].sum())
        assert abs(entry['overall']-sum(entry[k+'_contribution'] for k in groups))<1e-12
        lines.append(entry)
    return dict(estimates=estimates(lines), count={k:sum(r[k] for r in lines)
                for k in lines[0] if k.endswith('_answers')}, seeds=list(range(880801,880814)), lines=lines)


if __name__ == '__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 periods.py TEMPORAL')
    print(json.dumps(calculate(sys.argv[1]), indent=2, allow_nan=False))
