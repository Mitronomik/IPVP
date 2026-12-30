"""Export one row per held-out fork from the frozen numeric ledger."""
from pathlib import Path
import csv
import io
import sys
import numpy as np


def export(root):
    with np.load(Path(root)/'test.npz',allow_pickle=False) as z:
        records = dict(z)
    errors = .8*records['current']+.2*records['old']+records['mac']*5.e-10
    costs = errors.mean(-1)
    report = io.StringIO()
    writer = csv.writer(report,lineterminator='\n')
    writer.writerow(['source','line','continuation','context','width','rate','request','stage','decision',
                     'pred_A','pred_T','pred_next1','pred_next2','pred_growth','fee','updates_at_start',
                     'total_mac','final_width','loss','F_direct','G_direct','F_selected_stage','G_selected_stage',
                     'growth_gap_direct','growth_gap_selected','growth_gap_tail_direct','growth_gap_tail_selected'])
    contexts = ('000-0','010-0','100-0','001-1','111-1','111-0','010-1','100-1')
    paths = {(0,0):'direct',(1,1):'A',(2,2):'T',(1,3):'AT',(2,3):'TA',(2,4):'TT'}
    for i,ids in enumerate(records['seeds']):
        for j,c in enumerate(contexts):
            trace = records['trace'][i,j]
            first,stage,act = map(int,trace[:3])
            width,lr = records['x'][i,j,:2]
            bill = records['mac'][i,j,stage,act]
            v = costs[i,j]
            tail = errors[i,j,:,:,3:].mean(-1)
            writer.writerow([*ids,c,int(width),lr,paths[(first,stage)],stage,'G' if act else 'F',
                             *trace[3:5],trace[5] if first else '',trace[6] if first==2 else '',trace[7],
                             records['fees'][i,j,stage],records['steps'][i,j,stage,act,0],bill.sum(),
                             int(width)+act*3,v[stage,act],*v[0],*v[stage],
                             v[0,0]-v[0,1],v[stage,0]-v[stage,1],tail[0,0]-tail[0,1],tail[stage,0]-tail[stage,1]])
    return report.getvalue()


if __name__=='__main__':
    print(export(sys.argv[1]),end='')
