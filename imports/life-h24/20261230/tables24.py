"""Descriptive calibration on held-out paid slots, by forecast and panel."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def write(src,dest):
    with (dest/'calibration.csv').open('w',newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['panel','predictor','slot','lower','upper','count','mean_prediction','observed','brier'])
        for part in ('test','confirm'):
            with np.load(src/(part+'.npz'),allow_pickle=False) as d:
                y = d['diag'][:,:,::3]==d['cause'][:,:,::3,None]
                for source in ('pred','blind_pred'):
                    for j in (0,1):
                        z = d[source][:,:,::3,j+1]
                        for lo in range(10):
                            idx = np.minimum((10*z).astype(int),9)==lo
                            if idx.any():
                                writer.writerow([part,source,'AB'[j],lo/10,(lo+1)/10,int(idx.sum()),
                                                 z[idx].mean(),y[...,j][idx].mean(),
                                                 ((z[idx]-y[...,j][idx])**2).mean()])
    summary = json.loads((src/'summary.json').read_text())
    with (dest/'outcomes.csv').open('w',newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['panel','mode','J','buys','fixed_slot_accuracy','J_stable','J_swap',
                         'J_memory','J_physical','J_both','J_joint'])
        for part in ('test','confirm'):
            q = summary[part]
            for k,v in q['J'].items():
                writer.writerow([part,k,v,np.mean(q['purchases'][k]),q['correct'].get(k,''),
                                 *np.array(q['means'][k]).reshape(6,2).mean(1)])


if __name__=='__main__':
    write(Path(sys.argv[1]),Path(sys.argv[2]))
