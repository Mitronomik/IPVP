"""Descriptive event exports from the preregistered line ledger."""
from pathlib import Path
import csv
import gzip
import io
import json
import sys
import numpy as np
from scipy.stats import t as student


def export(results,dest):
    stages = ('first','repeat','change','return')
    worlds = ('restore','distort','stable')
    report = {}
    with (dest/'events.csv.gz').open('xb') as fd, gzip.GzipFile(
            filename='',mode='wb',fileobj=fd,mtime=0) as archive, io.TextIOWrapper(
            archive,encoding='utf-8',newline='') as stream, (dest/'windows.csv').open(
            'x',encoding='utf-8',newline='') as curves:
        events = csv.writer(stream,lineterminator='\n')
        rows = csv.writer(curves,lineterminator='\n')
        events.writerow(('panel','seed','line','world','tick','a','b','stage','cause',
                        'high','previous_witness','honest','cue','full_route','previous_action',
                        'full_action','always_action','never_action','full_J','always_J','never_J',
                        'forced_read_action','forced_hold_action','forced_read_J','forced_hold_J'))
        rows.writerow(('panel','boundary','offset','world','lines','faithful','applicable',
                       'read','read_and_changed','paid','keep','read_correct',
                       'full_J','always_J','never_J'))
        for panel in ('test','confirm'):
            with np.load(results/(panel+'.npz'),allow_pickle=False) as file:
                x = dict(file)
            full = x['action'][...,0]
            prev = np.zeros_like(full)
            prev[:,:,1:] = full[:,:,:-1]
            for i,w,t in np.ndindex(full.shape):
                k = i,w,t
                events.writerow((panel,*x['ids'][i],worlds[w],t,*x['bounds'][i],
                                 stages[x['stage'][i,t]],x['cause'][i,t],int(x['high'][k]),
                                 x['witness'][i,t-1] if t else -1,int(x['honest'][k]),
                                 x['cue'][k],x['route'][k][0],prev[k],*x['action'][k],
                                 *x['J'][k],*x['alternatives'][k],*x['local'][k]))
            report[panel] = {}
            n = len(full)
            is_read = x['route'][...,0]==1
            applicable = x['cue']==x['cause'][:,None,:]
            paid = x['route'][...,0]>=2
            for z,label in enumerate(('drop','return')):
                bound = x['bounds'][:,z]
                for off in range(-6,14):
                    for w,key in enumerate(worlds):
                        idx = np.arange(n),w,bound+off
                        read = is_read[idx]
                        picked = int(read.sum())
                        count_paid = int(paid[idx].sum())
                        rows.writerow((panel,label,off,key,n,int(x['honest'][idx].sum()),
                                       int(applicable[idx].sum()),picked,
                                       int((read&(full[idx]!=prev[idx])).sum()),count_paid,
                                       n-picked-count_paid,int((read&applicable[idx]).sum()),
                                       *x['J'][idx].mean(0)))
                good,focus = (2,1) if z==0 else (0,0)
                ticks = bound[:,None]+np.arange(6,12)
                ix = np.arange(n)[:,None],focus,ticks
                gate = is_read[np.arange(n)[:,None],good,ticks].sum(1)-is_read[np.arange(n)[:,None],1,ticks].sum(1)
                saving = x['local'][ix][...,z]-x['J'][ix][...,0]
                switch = full[ix]!=x['alternatives'][ix][...,z]
                active = is_read[ix]&(full[ix]!=prev[ix])
                alt = is_read[np.arange(n)[:,None],good,ticks]&(full[np.arange(n)[:,None],good,ticks]!=prev[np.arange(n)[:,None],good,ticks])
                ref = is_read[np.arange(n)[:,None],1,ticks]&(full[np.arange(n)[:,None],1,ticks]!=prev[np.arange(n)[:,None],1,ticks])
                change_rate = (alt.sum(1)-ref.sum(1))/6
                shift = float(change_rate.mean())
                radius = float(student.isf(.025,n-1)*change_rate.std(ddof=1)/np.sqrt(n))
                np.testing.assert_allclose(saving[~switch],0.,atol=1.e-13,rtol=0.)
                report[panel][label] = dict(lines_up=int((gate>0).sum()),lines_down=int((gate<0).sum()),
                    lines_tied=int((gate==0).sum()),used=int(is_read[ix].sum()),used_to_change=int(active.sum()),
                    applied_correct=int((active&applicable[ix]).sum()),applied_wrong=int((active&~applicable[ix]).sum()),
                    changed_delta=[shift,shift-radius,shift+radius],
                    changed_good=int(alt.sum()),changed_distort=int(ref.sum()),altered=int(switch.sum()),
                    local_better=int(((saving>0)&switch).sum()),local_worse=int(((saving<0)&switch).sum()),
                    local_tie=int(((saving==0)&switch).sum()))
    with (dest/'diagnostic.json').open('x') as out:
        out.write(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B export21.py RESULTS EXISTING_DESTINATION')
    export(Path(sys.argv[1]),Path(sys.argv[2]))
