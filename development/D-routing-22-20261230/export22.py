"""CSV export of D-routing-22 paired lines and decision-level diagnostics."""
import csv
import gzip
from io import StringIO
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np


def export(root,out,dest):
    dest.mkdir(exist_ok=False)
    summary = json.loads((out/'summary.json').read_text())
    with (dest/'lives.csv').open('w',newline='',encoding='utf-8') as f,np.load(out/'paired.npz',allow_pickle=False) as archive:
        rows = csv.writer(f,lineterminator='\n')
        rows.writerow('panel series line width mode J_main J_null J_last J_false late_main mse_main probe_main change_main '
                      'n_main early_main first_main last_main n_null eligible attempt helpful free_gain no_waste joint common'.split())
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
            ticks.writerow('panel series line width world t cause cue previous route action paid remaining J lower dp_gap '
                           'immediate extended last_token legacy threshold paced clock reverse short medium'.split())
            for i,(series,line) in enumerate(v['seeds']):
                base = [panel,series,line,d['width'][i]]
                for k,mode in enumerate(summary['modes']):
                    bought = np.flatnonzero(d['route'][i,0,:,k]>=2)
                    rows.writerow([*base,mode,*v['J'][i,:,k],v['late'][i,k],*v['parts'][i,k],
                                   len(bought),(bought<24).sum(),bought[0] if len(bought) else -1,
                                   bought[-1] if len(bought) else -1,(d['route'][i,1,:,k]>=2).sum(),
                                   int(v['eligible'][i,k]),int(v['attempt'][i,k]),int(v['helpful'][i,k]),
                                   v['free_gain'][i,k],int(v['no_waste'][i,k]),int(v['joint'][i,k]),int(v['common'][i])])
                for w,t in np.ndindex(4,48):
                    ix = i,w,t
                    q = d['route'][ix]
                    prev = d['action'][i,w,t-1,0] if t else 0
                    ticks.writerow([*base,w,t,d['cause'][ix],d['cue'][ix],prev,q[0],d['action'][ix][0],
                                    int(q[0]>=2),v['remaining'][ix],d['J'][ix][0],v['lower'][i,w],v['dp_gap'][ix],
                                    v['immediate'][ix],v['extended'][ix],v['last_token'][ix],*q[[3,7,4,5,6,1,2]]])
            (dest/(panel+'.csv.gz')).write_bytes(gzip.compress(buf.getvalue().encode('utf-8'),mtime=0))
            print(panel,'1536 policy lines and 24576 full decisions exported')


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B export22.py LIFE_RESULTS ROUTE_RESULTS NEW_TABLES')
    export(*map(Path,sys.argv[1:]))
