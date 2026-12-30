"""Print per-context decisions from the archived test ledger as CSV."""
import csv
from pathlib import Path
import sys
import numpy as np


def export(root,out):
    with np.load(Path(root)/'decisions.npz',allow_pickle=False) as data:
        keys,prices = data['seeds'],data['cost']
        table = csv.writer(out,lineterminator='\n')
        table.writerow(['source','line','stream','history','menu','net','last','unordered','swap','rule',
                        'a0','a1','a2','a3','optimal','loss','gap','current','old','mac',
                        'cost_L','cost_M','cost_E','cost_G','gain_M','gain_E','gain_G'])
        for key,options in (('pair',(1,3)),('all',(0,1,2,3))):
            methods = data[key]
            members = data[key+'_members'][:,0]
            preds = data['scores'][:,0].mean(0)
            for i,j in np.ndindex(methods.shape[:2]):
                row = methods[i,j]
                a = row[0]
                v = prices[i,j]
                optimum = min(options,key=lambda k:v[k])
                table.writerow([*keys[i],j,key,*row[:5],*members[:,i,j],optimum,v[a],v[a]-v[optimum],
                                data['current'][i,j,a],data['old'][i,j,a],data['mac'][i,j,a]+10000/6,
                                *v,*preds[i,j,1:]])


if __name__=='__main__':
    export(Path(sys.argv[1]),sys.stdout)
