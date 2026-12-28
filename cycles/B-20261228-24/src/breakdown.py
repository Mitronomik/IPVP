"""Descriptive cross-tabulation after the prespecified analyses. No new fitting."""
import sys
from pathlib import Path
import numpy as np
from metrics import write
from cohort import ROOT,POOL
from learner import read

def collect(dest):
    rows=[]
    for info in POOL:
        _,d=read(ROOT/f"artifacts/run_{info['seed']}.zip")
        mode=d['mode']
        choice=d['active']
        readout=d['readout']
        u=mode==3
        sel=u&(choice!=3)
        idx=np.flatnonzero(sel)
        forecast=d['values'][idx,choice[sel]]-.15
        actual=d['gross'][idx,choice[sel]]-.15
        table={}
        for i,k in enumerate('DSMU'):
            scope=mode==i
            table[k+'_appropriate']=int((choice[scope]==i).sum())
            table[k+'_decoded']=int((readout[scope]==i).sum())
            table[k+'_both']=int(((readout[scope]==i)&(choice[scope]==i)).sum())
        rows.append(dict(**info,**table,U_spent=int(sel.sum()),U_decoded_but_paid=int((sel&(readout==3)).sum()),
                         U_predicted_paid_net=forecast.mean(),U_actual_paid_net=actual.mean(),
                         U_max_gross=d['values'][u].max(1).mean(),U_average_gross=d['values'][u].mean(),
                         U_answers=int((d['answer'][idx,:,choice[sel]]==d['truth'][idx]).sum()),
                         U_scored=int(len(idx)*8),M_correct_before=int((d['prior'][mode==2]==d['truth'][mode==2]).sum())))
    write(dest/'counts.csv',rows)
if __name__=='__main__':
    collect(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
