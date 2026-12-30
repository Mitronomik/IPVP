"""Recreate the readable test and confirmation ledgers from numerical archives."""
import csv
from pathlib import Path
import sys
import io
import numpy as np


def export(root):
    buf = io.StringIO()
    table = csv.writer(buf,lineterminator='\n')
    table.writerow('group series line fork law gap n0 n1 route act write read_key read_value reward feedback mse_current mse_old total_mac steps trial_mac gap_mac memory_mac total_loss'.split())
    for name in ('test','confirm'):
        with np.load(root/(name+'.npz'),allow_pickle=False) as d:
            seeds,law,gap,log = (d[k] for k in ('seeds','law','gap','log'))
        for i,(seed,line) in enumerate(seeds):
            for t,r in enumerate(log[i,0]):
                table.writerow([name,seed,line,t,law[i,t],gap[i,t],int(r[0]),int(r[1]),
                                'FGT'[int(r[2])],'FG'[int(r[3])],*map(int,r[4:7]),*r[7:11],
                                *map(int,r[11:]),.8*r[9]+.2*r[10]+5.e-10*r[11]])
    return buf.getvalue()


def cost_table(root):
    buf = io.StringIO()
    table = csv.writer(buf,lineterminator='\n')
    table.writerow('series line width law extra_F_steps standard matched best_at_matched_price original_plan direct_F reset_G paid_G paid_F_plus paid_G_plus selected_plus'.split())
    with np.load(root/'records.npz',allow_pickle=False) as z:
        a = z['actions']
        v = (z['ledger'] @ np.array([.8,.2,5.e-10,0.])).mean(-1)
        for i,ids in enumerate(z['seeds']):
            p,q = a[i]
            table.writerow([*ids,z['width'][i],z['law'][i],z['extra'][i],'FG'[p],'FG'[q],
                            'FG'[v[i,3].argmin()],v[i,2,p],v[i,0,0],v[i,1,1],v[i,2,1],*v[i,3],v[i,3,q]])
    return buf.getvalue()


if __name__=='__main__':
    root = Path(sys.argv[1])
    print((cost_table if root.parent.name=='probe_cost' else export)(root),end='')
