"""Readable log. Hidden motor, law and branch values are scoring fields."""
import csv
from pathlib import Path
import sys
import numpy as np


def score(a):
    return float((.8*a[:,0]+.2*a[:,1]+5.e-10*a[:,2]).mean())


def export(root):
    w = csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('part seed line decision law quarterturn width after route prior final expected_G expected_T robust_G robust_T paid_mac actual_J JF JG JTF JTG'.split())
    for name in ('test','confirm'):
        d = np.load(root/(name+'.npz'),allow_pickle=False)
        for i,t in np.ndindex(128,4):
            a,b,n,m,prefer,fee = d['log'][i,0,t,:6].astype(int)
            row = [name,*d['seeds'][i],t+1,d['law'][i,t],d['motor'][i,t],n,m,'FGT'[a],'FG'[prefer],'FG'[b]]
            options = [score(d['panel'][i,t,p,k]) if (not p and not k) or n<9 else ''
                       for p,k in np.ndindex(2,2)]
            w.writerow([*row,*d['predictions'][i,t,0].mean(0),*d['scores'][i,t,0,1:],fee,
                        score(d['ledger'][i,0,t]),*options])


if __name__=='__main__':
    export(Path(sys.argv[1]))
