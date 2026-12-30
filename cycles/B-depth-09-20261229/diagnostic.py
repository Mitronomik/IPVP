"""Exploratory paired contrasts from the saved decisions, without training."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def ci(xs):
    a = np.array(xs,dtype=float)
    m = float(a.mean())
    h = float(2.178813*a.std(ddof=1)/np.sqrt(len(a)))
    return [m,m-h,m+h]


def compare(data,panel,policies):
    get = lambda k:data[panel+'_'+k]
    z = get('choices')
    prices = data['tariffs'][None,:,None]
    error = (get('p').astype(float)-get('y')[:,None])**2
    idx = np.arange(len(error))[:,None]
    actions = np.array([0,1,1,2])[z]
    earned = .24-error[idx[:,:,None],z]-actions*prices
    a,b,p,q = [earned[:,:,i] for i in [0,8,14,15]]
    # Average the two possible orders of replacing payment and resource.
    pay = ((a-p)+(q-b))*.5
    resource = ((a-q)+(p-b))*.5
    np.testing.assert_allclose(pay+resource,a-b,rtol=0,atol=1.e-14)
    split,joint = get('proposal'),get('joint_proposal')
    both_paid = (z[:,:,0]>0)&(z[:,:,8]>0)
    out = dict(payment=pay.mean(),resource=resource.mean(),
               pay_disagree=((z[:,:,0]>0)!=(z[:,:,8]>0)).mean(),
               resource_disagree=(split!=joint).mean(),
               resource_disagree_both_paid=((split!=joint)&both_paid).sum()/both_paid.sum())
    for j,key in enumerate(('low','mid','high')):
        out['payment_'+key] = pay[:,j].mean()
        out['resource_'+key] = resource[:,j].mean()
        out['start_split_'+key] = (z[:,j,0]>0).mean()
        out['start_joint_'+key] = (z[:,j,8]>0).mean()
        out['start_teacher_'+key] = (z[:,j,1]>0).mean()
    # Diagnostic only. With budget fixed to 0,1,2 per snapshot,
    # only a quota of one can make the proposed resource matter.
    for arm,i in [('split',0),('joint',8)]:
        one = actions[:,:,i]==1
        out['one_'+arm] = one.mean()
        out['resource_fixed_'+arm] = ((error[idx,joint]-error[idx,split])*one).mean()
    for arm in ('joint','flat','weighted','direct','rule','teacher'):
        for field in ('charged','accuracy','mse','cost','quota','excess'):
            out[field+'_vs_'+arm] = float(policies['split'][field])-float(policies[arm][field])
    return out


def run(folder):
    with open(folder/'policies.csv') as f:
        policies = {(int(r['seed']),r['panel'],r['arm']):r for r in csv.DictReader(f)}
    output = {}
    for panel in ('held','base','new'):
        rows = {}
        for seed in range(49001,49014):
            with np.load(folder/f'line{seed}.npz',allow_pickle=False) as data:
                inputs = {arm:r for (k,v,arm),r in policies.items() if seed==k and v==panel}
                rows[seed] = compare(data,panel,inputs)
        stats = {k:ci([r[k] for r in rows.values()]) for k in rows[49001]}
        output[panel] = dict(estimates=stats,lines=rows)
    return output


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
