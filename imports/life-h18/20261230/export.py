"""Readable, one row per full decision. Alternatives at the width limit are missing."""
import csv
from pathlib import Path
import sys
import numpy as np


def cost(a):
    return float((.8*a[:,0]+.2*a[:,1]+5e-10*a[:,2]).mean())


def export(root):
    w = csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('part seed line decision law warm n next route prefer act paid_mac qF qG qT J JF JG JTF JTG'.split())
    for name in ('test','confirm'):
        d = np.load(root/(name+'.npz'),allow_pickle=False)
        for i,t in np.ndindex(128,4):
            a,b,n,m,prefer,fee = d['log'][i,0,t,:6].astype(int)
            row = [name,*d['seeds'][i],t+1,d['law'][i,t],d['warm'][i],n,m,'FGT'[a],'FG'[prefer],'FG'[b],fee]
            options = [cost(d['panel'][i,t,p,k]) if (not p and not k) or n<9 else ''
                       for p,k in np.ndindex(2,2)]
            w.writerow([*row,*d['scores'][i,0,t],cost(d['ledger'][i,0,t]),*options])


if __name__=='__main__':
    export(Path(sys.argv[1]))
