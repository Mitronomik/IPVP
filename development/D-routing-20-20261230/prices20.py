"""Descriptive tariff stress test. Same possible outcomes, changed tariff in choice and score."""
import csv
from pathlib import Path
import sys
import numpy as np


def evaluate(root,out):
    w = csv.writer(out,lineterminator='\n')
    w.writerow(['group','scale','skip','knockout','reverse','neutral','mse','repair_fee','diagnostic_fee',
                'J','J_skip','J_knockout','J_reverse','J_neutral','best_fixed','gain_vs_best_fixed',
                'gain_vs_uniform','J_keep_routes','gain_vs_keep_routes'])
    for name in ('test','confirm'):
        with np.load(root/(name+'.npz'),allow_pickle=False) as d:
            tariffs = d['tariff'][:,None,:,:]
            scores = d['scores']
            actions = d['qaction']
            original = d['route'][...,d['modes'].tolist().index('full')]
            mse = np.take_along_axis(d['loss'],actions,axis=3)
            repair = .00025*(actions!=0)
            fields = ('skip','knockout','reverse','neutral')
            for scale in (0.,.25,.5,1.,1.5,2.,4.,8.):
                route = (scores+(scale-1)*tariffs).argmin(axis=-1)
                if scale==1.:
                    np.testing.assert_array_equal(route,original)
                p = np.broadcast_to(scale*tariffs,mse.shape)
                cost = mse+repair+p
                k = (*np.indices(route.shape),route)
                chosen = cost[k].mean()
                fixed = cost.mean(axis=(0,1,2))
                held = np.take_along_axis(cost,original[...,None],axis=3).mean()
                w.writerow([name,scale,*np.bincount(route.ravel(),minlength=4),
                            mse[k].mean(),repair[k].mean(),p[k].mean(),chosen,*fixed,fields[fixed.argmin()],
                            fixed.min()-chosen,fixed.mean()-chosen,held,held-chosen])


if __name__=='__main__':
    evaluate(Path(sys.argv[1]),sys.stdout)
