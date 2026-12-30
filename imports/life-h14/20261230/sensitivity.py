"""Descriptive repricing only. No reoptimisation or retraining."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t


def describe(root):
    meta = json.loads((root/'summary.json').read_text())
    price = meta['price']
    modes = meta['modes']
    rows = []
    for i in range(3):
        for j in range(16):
            with np.load(root/f'fork_{i}_{j:02}.npz',allow_pickle=False) as d:
                a = d['records']
                k = int(d['k'])
            y = a[...,11].copy()
            y[1,:,k:] = a[1,:,k:,12]
            data = np.stack((y,a[...,7]),-1)
            rows.append([data.mean((0,2)),data[0,:,:k].mean(1),
                         data[0,:,k:].mean(1),data[1,:,k:].mean(1)])
    out = {}
    for period,values in zip(('all','prefix','stable_tail','switch_tail'),np.stack(rows).swapaxes(0,1)):
        out[period] = {}
        for j,mode in enumerate(modes):
            table = {}
            for factor in (0,1,2):
                v = values[...,0]+values[...,1]*(price*factor)
                delta = v[:,j]-v[:,0]
                hw = t.ppf(.975,47)*delta.std(ddof=1)/np.sqrt(48)
                table[str(factor)] = dict(loss=v[:,j].mean(),gain=delta.mean(),
                                           low=delta.mean()-hw,high=delta.mean()+hw)
            out[period][mode] = dict(mse=values[:,j,0].mean(),mac=values[:,j,1].mean(),price=table)
            if period=='all':
                np.testing.assert_allclose(table['1']['loss'],meta['means'][mode+'_loss'],atol=1.e-12,rtol=0)
    return out


if __name__=='__main__':
    print(json.dumps(describe(Path(__file__).resolve().parent/'results'),indent=2,allow_nan=False))
