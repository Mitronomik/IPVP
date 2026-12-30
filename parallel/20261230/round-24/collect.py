"""Join the four studies without treating repeated views of one trajectory as replications."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent


def collect(roots):
    design = json.loads((ROOT/'studies.json').read_text())
    studies = [json.loads((r/'results/summary.json').read_text()) for r in roots]
    support = json.loads((ROOT/'transfer/results/summary.json').read_text())
    paths = json.loads((roots[3]/'paths.json').read_text())
    gates,panels = {},{}
    for spec,study in zip(design,studies,strict=True):
        gates[spec['id']] = all(study[p]['primary'] and study[p]['practical'] for p in ('test','confirm'))
        assert study['passed']==gates[spec['id']]
    for name in ('test','confirm'):
        life,route,temporal,depth = [s[name] for s in studies]
        raw = roots[0]/'results'/(name+'.npz')
        assert hashlib.sha256(raw.read_bytes()).hexdigest()==temporal['input_sha256']
        with np.load(raw,allow_pickle=False) as d:
            q = d['route']
            when = (d['bounds'][:,1,None]-1)//3*3-3*np.arange(3)
            address = q[np.arange(128)[:,None,None],[2,3],when[:, :,None],:]
            late = (address==np.array([3,2])[None,None,:,None]).mean((0,1,2))
            np.testing.assert_allclose(late[0],route['share']['X'])
            modes = d['modes'].tolist()
            loss = np.take_along_axis(d['loss'],d['action'],axis=-1).mean((0,1,2))
            np.testing.assert_allclose(d['J'].mean((0,1,2)),[life['J'][k] for k in d['modes']])
            for i,k in enumerate(d['modes']):
                np.testing.assert_allclose(route['policy'][k]['J'],life['means'][k])
            assert len(d['seeds'])==128
            buy = (q>=2).sum(2).mean((0,1))
            assert all(buy[j]==16 for j in (0,1,2,3,4,5,6,9,10,11))
        aux = support[name]['stats']
        panels[name] = dict(decisions=q.size,lines=128,
            primary={k:s[name]['primary'] for k,s in zip(gates,studies)},
            practical={k:s[name]['practical'] for k,s in zip(gates,studies)},
            cost=life['J'],brier=life['Brier'],accuracy=life['correct'],
            physical_mse=dict(zip(modes,loss.tolist())),
            free_buys=float(buy[7]),full_late=late[0],ema_late=late[4],
            residual=temporal['residuals']['sensor']['mean'],
            depth_choices=depth['counts']['full'],depth_cost=depth['J'],
            source_error_reduction=1-depth['error']['full']/depth['error']['random'],
            corrupt_share_of_gap=paths[name]['same_parent']['corrupt_share_of_gap'],
            joint=aux['full']['joint'],threshold_joint=aux['one']['joint'],ema_joint=aux['ema']['joint'])
    return dict(passed=all(gates.values()),studies=gates,supplement=support['passed'],cohorts=panels)


if __name__=='__main__':
    if len(sys.argv)!=5 or not __debug__:
        raise SystemExit('python3 -B collect.py LIFE ROUTING TEMPORAL DEPTH')
    print(json.dumps(collect([Path(p) for p in sys.argv[1:]]),indent=2,allow_nan=False))
