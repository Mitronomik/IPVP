"""Readable export of H16-S requests and matched loss comparisons."""
from pathlib import Path
import csv
import io
import sys
import numpy as np


def export(root):
    with np.load(Path(root)/'records.npz',allow_pickle=False) as archive:
        d = dict(archive)
    out = io.StringIO()
    table = csv.writer(out,lineterminator='\n')
    methods = ('full','parent','hidden','stop')
    table.writerow(['source','line','continuation','history','future','width','query',
                    'pred_A','pred_T','pred_T_after_A']+
                   [k+'_act' for k in methods]+[k+'_loss' for k in methods]+
                   [k+'_minus_full' for k in methods[1:]])
    costs = (d['ledger'][...,:3] @ np.array([.8,.2,5.e-10])).mean(-1)
    contexts = ('0000','0100','1000','0011','1111','1110','0101','1001')
    for i,ids in enumerate(d['seeds']):
        for j,c in enumerate(contexts):
            first,paid = d['selected'][i,j]
            route = {(0,0):'direct',(1,0):'A',(2,1):'T',(1,1):'AT'}[first,paid]
            gate = d['gate'][i,j]
            row = [*ids,c[:3],c[3],int(d['x'][i,j,0]),route,*gate[:2],gate[2] if first==1 else '']
            if not paid:
                table.writerow(row+['']*8+[0]*3)
                continue
            act = (d['scores'][i,j]>0).astype(int)
            loss = costs[i,j,[1,1,1,0],act]
            table.writerow(row+['FG'[k] for k in act]+list(loss)+list(loss[1:]-loss[0]))
    return out.getvalue()


def compare(a,b):
    if {p.name for p in a.iterdir()}!={p.name for p in b.iterdir()}:
        raise ValueError('Different files')
    n = 0
    for p in sorted(a.glob('*.npz')):
        with np.load(p,allow_pickle=False) as left,np.load(b/p.name,allow_pickle=False) as right:
            if set(left.files)!=set(right.files):
                raise ValueError('Different arrays')
            for k in left.files:
                np.testing.assert_array_equal(left[k],right[k],strict=True)
                n += 1
    if n!=18 or (a/'summary.json').read_bytes()!=(b/'summary.json').read_bytes():
        raise ValueError('Reproduction mismatch')
    print(n,'arrays exactly reproduced, summary identical')


if __name__=='__main__':
    if len(sys.argv)==2:
        print(export(Path(sys.argv[1])),end='')
    elif len(sys.argv)==3:
        compare(*map(Path,sys.argv[1:]))
    else:
        raise SystemExit('python3 -B inspect_signal.py results [REPEAT]')
