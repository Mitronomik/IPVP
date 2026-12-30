"""CSV exports of D-routing-23 policy lines, event windows and full decisions."""
import csv
import gzip
from io import StringIO
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np


def write_csv(dest,buf):
    dest.write_bytes(gzip.compress(buf.getvalue().encode('utf-8'),mtime=0))


def export(root,out,dest):
    dest.mkdir(exist_ok=False)
    summary = json.loads((out/'summary.json').read_text())
    events = StringIO()
    windows = csv.writer(events,lineterminator='\n')
    fields = ('pause','stock','n','changes','paid_at_signal','useful','opportunities','feasible',
              'first','delay','waiting_cost','window','after_paid','after_helpful','after_J')
    windows.writerow(['panel','series','line','width','s','mode','world',*fields])
    with (dest/'lives.csv').open('w',newline='',encoding='utf-8') as f,np.load(out/'paired.npz',allow_pickle=False) as archive:
        rows = csv.writer(f,lineterminator='\n')
        rows.writerow(['panel','series','line','width','s','mode','no_waste','available','eligible',
                       'attempt','helpful','free_gain','joint','mixed_J','delay',
                       *[f'{k}{j}' for k in ('J','spent','changed') for j in range(10)]])
        for panel in ('test','confirm'):
            v = {k[len(panel)+1:]:archive[k] for k in archive if k.startswith(panel+'_')}
            path = root/(panel+'.npz')
            assert sha256(path.read_bytes()).hexdigest()==summary['inputs'][path.name]
            with np.load(path,allow_pickle=False) as z:
                d = dict(z)
            np.testing.assert_array_equal(v['seeds'],d['seeds'])
            np.testing.assert_array_equal(d['modes'],summary['modes'])
            buf = StringIO()
            ticks = csv.writer(buf,lineterminator='\n')
            ticks.writerow(['panel','series','line','width','s','world','t','cause','cue','previous','action','paid',
                            'remaining','J','gain','possible',*summary['modes']])
            stock = 16-(d['route'][...,0]>=2).cumsum(2)
            for i,(series,line) in enumerate(v['seeds']):
                base = [panel,series,line,d['width'][i],v['switch'][i]]
                for k,mode in enumerate(summary['modes']):
                    rows.writerow([*base,mode,int(v['no_waste'][i,k]),v['available'][i,k],int(v['eligible'][i,k]),
                                   int(v['attempt'][i,k]),int(v['helpful'][i,k]),v['free_gain'][i,k],int(v['joint'][i,k]),
                                   v['window'][i,:,k].mean(),v['delay'][i,[0,3],k].mean(),
                                   *v['J'][i,:,k],*v['spent'][i,:,k],*v['changed'][i,:,k]])
                    for j,w in enumerate(summary['events']):
                        windows.writerow([*base,mode,w,*[v[name][i,j,k].item() for name in fields]])
                for w,t in np.ndindex(10,48):
                    ix = i,w,t
                    q = d['route'][ix]
                    prev = d['action'][i,w,t-1,0] if t else 0
                    ticks.writerow([*base,w,t,d['cause'][ix],d['cue'][ix],prev,d['action'][ix][0],int(q[0]>=2),
                                    stock[i,w,t-1] if t else 16,d['J'][ix][0],v['gain'][ix],int(v['possible'][ix]),*q])
            write_csv(dest/(panel+'.csv.gz'),buf)
            print(panel,'1536 policy lines, 6144 windows and 61440 decisions exported')
    write_csv(dest/'events.csv.gz',events)


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B export23.py LIFE_RESULTS ROUTE_RESULTS NEW_TABLES')
    export(*map(Path,sys.argv[1:]))
