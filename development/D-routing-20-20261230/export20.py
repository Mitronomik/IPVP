"""Readable event ledger including unselected diagnostic consequences."""
import csv
from pathlib import Path
import sys
import numpy as np


def write(root):
    w = csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['group','seed','line','history','incident','width','cause','selected_probe','action',
                'without_tariff','MSE','repair_fee','diagnostic_fee','J','J_skip','J_knockout',
                'J_reverse','J_neutral','net_gain','gain_schedule','gain_type','gain_timing'])
    with np.load(root/'paired.npz',allow_pickle=False) as data:
        for name in ('test','confirm'):
            d = {k[len(name)+1:]:data[k] for k in data.files if k.startswith(name+'_')}
            for i,h,t in np.ndindex(128,3,4):
                at = i,h,t
                probe = d['route'][at]
                action = d['qaction'][at][probe]
                w.writerow([name,*d['seeds'][i],h,t,d['width'][i],('SELF','MOTOR','WORLD')[d['cause'][at]],
                           probe,action,d['no_price'][at],d['mse'][at][probe],.00025*(action!=0),
                           d['tariff'][i,t,probe],d['actual'][at],*d['J'][at],
                           d['gain'][at][0],*d['gain'][at][5:]])


if __name__=='__main__':
    write(Path(sys.argv[1]))
