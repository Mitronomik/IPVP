"""Post hoc check for redundant computation, under the specific frozen core only."""
import json
from pathlib import Path
import sys
import numpy as np


def ci(z):
    x = np.asarray(z)
    assert x.shape==(13,)
    h = x.std(ddof=1)*2.178813/np.sqrt(13)
    return [x.mean(),x.mean()-h,x.mean()+h]


def inspect(folder):
    names = json.loads((folder/'versions.json').read_text())['policies']
    out = {}
    for panel in ('base','new','held'):
        records = []
        for seed in range(47001,47014):
            with np.load(folder/f'line{seed}.npz',allow_pickle=False) as z:
                acts,x,p = [z[panel+'_'+k] for k in ('choices','x','p')]
                price = z['tariffs']
                y = z[panel+'_y']
            zero = x[:,5]==0
            # At zero signed neighbour balance the next message is the zero vector.
            np.testing.assert_array_equal(p[zero,0],p[zero,1])
            np.testing.assert_array_equal(p[zero,2],p[zero,3])
            # Keeping the existing controller evaluations preserves their MAC costs.
            # A requested C can use the current forecast without executing another pass.
            skipped = zero[:,None,None] & ((acts==1) | (acts==3))
            reduced = acts-skipped.astype(np.int8)
            idx = np.arange(len(p))[:,None,None]
            np.testing.assert_array_equal(p[idx,acts],p[idx,reduced])
            quota = (acts>0).astype(int)+(acts==3)
            after = quota-skipped
            cost = skipped*price[None,:,None]
            score = .24-(p[idx,acts].astype(float)-y[:,None,None])**2-quota*price[None,:,None]
            record = dict(zero=zero.mean())
            for key in ('masked','full','teacher','direct','direct_masked','rule','old_student','old_direct'):
                j = names.index(key)
                record[key+'_skip'] = skipped[:,:,j].mean()
                record[key+'_vs_teacher'] = (score[:,:,j]-score[:,:,1]).mean()
                record[key+'_gain'] = cost[:,:,j].mean()
                record[key+'_excess_before'] = np.maximum(0,quota[:,:,j]-quota[:,:,1]).mean()
                record[key+'_excess_after'] = np.maximum(0,after[:,:,j]-after[:,:,1]).mean()
            for k in ('teacher','full','rule'):
                record['gain_over_'+k] = record['masked_gain']-record[k+'_gain']
            records.append(record)
        out[panel] = dict(estimates={k:ci([r[k] for r in records]) for k in records[0]},
                          teacher_tolerance_only={k:sum(int(r[k]>=-.002) for r in records)
                                                  for k in records[0] if k.endswith('_vs_teacher')})
    return out


if __name__ == '__main__':
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit('python3 diagnostic.py results')
    print(json.dumps(inspect(Path(sys.argv[1])),indent=2,allow_nan=False))
