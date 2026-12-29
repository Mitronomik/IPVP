"""Exploratory paired decomposition using only scored records."""
from pathlib import Path
import json
import sys
import numpy as np


def describe(folder):
    result = {}
    for panel in ('base','new'):
        rows = []
        for seed in range(46001, 46014):
            with np.load(folder/f'line{seed}.npz', allow_pickle=False) as z:
                action = z[panel+'_choices'].astype(int)
                p = z[panel+'_p'].astype(float)
                y = z[panel+'_y']
                tariffs = z['tariffs']
            cases = np.arange(len(y))
            order = (action > 0).astype(int) + (action == 3)
            error = (p[cases[:,None,None], action] - y[:,None,None])**2
            fee = order * tariffs[None,:,None]
            scores = .24 - error - fee
            s, t, d = (action[:, :, j] for j in range(3))
            row = dict(student_agreement=(s == t).mean(), direct_agreement=(d == t).mean(),
                       match_gain=(s == t).mean() - (d == t).mean(),
                       student_direct=(s == d).mean(), teacher_rise=(order[:,2,1] > order[:,0,1]).mean(),
                       direct_rise=(order[:,2,2] > order[:,0,2]).mean(),
                       student_rise=(order[:,2,0] > order[:,0,0]).mean())
            for j, arm in [(1,'teacher'),(2,'direct'),(3,'rule')]:
                difference = scores[:, :, 0] - scores[:, :, j]
                row[arm+'_raw'] = difference.mean()
                row[arm+'_error_gain'] = (error[:, :, j]-error[:, :, 0]).mean()
                row[arm+'_fee_gain'] = (fee[:, :, j]-fee[:, :, 0]).mean()
                for name, gain in zip(('low','mid','high'), difference.mean(0)):
                    row[arm+'_'+name] = gain
            # Account separately for buying too little/much and choosing the other source.
            delta = scores[:, :, 0] - scores[:, :, 1]
            for name, m in [('fewer', order[:, :, 0] < order[:, :, 1]),
                            ('more', order[:, :, 0] > order[:, :, 1]),
                            ('same_number', (s != t) & (order[:, :, 0] == order[:, :, 1]))]:
                row[name+'_fraction'] = m.mean()
                row[name+'_contribution'] = (m*delta).mean()
            assert abs(sum(v for k,v in row.items() if k.endswith('_contribution')) - delta.mean()) < 1e-12
            rows.append(row)
        values = {}
        for k in rows[0]:
            a = np.array([r[k] for r in rows])
            h = a.std(ddof=1)*2.178813/np.sqrt(13)
            values[k] = dict(mean=a.mean(), lo=a.mean()-h, hi=a.mean()+h, positive=int((a > 0).sum()))
        result[panel] = values
    return result


if __name__ == '__main__':
    print(json.dumps(describe(Path(sys.argv[1])), indent=2, allow_nan=False))
