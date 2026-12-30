"""Generate the offline view from 1,024 real evaluation decisions. No third-party JS."""
import json
from pathlib import Path
import sys
import numpy as np


def data(root):
    rows = []
    milli = lambda a: np.rint(1000*a).astype(int).tolist()
    for part in ('test','confirm'):
        path = root/'results'
        d = np.load(path/(part+'.npz'),allow_pickle=False)
        graph = np.load(path/(part+'-graph.npz'),allow_pickle=False)
        moves = np.load(path/(part+'-moves.npz'),allow_pickle=False)
        b = moves['names'].tolist().index('full')
        for i,t in np.ndindex(128,4):
            route,act,n,after = d['log'][i,0,t,:4].astype(int).tolist()
            j = d['panel'][i,t]
            loss = (.8*j[...,0]+.2*j[...,1]+5e-10*j[...,2]).mean(-1)
            rows.append(dict(n=n,next=after,route=route,act=act,rot=int(d['motor'][i,t]),
                b=milli(graph['edge'][i,t,:n,:n]),activity=milli(graph['node'][i,t,:n,8]),
                price=d['scores'][i,t,0,1:].round(7).tolist(),loss=loss.round(7).tolist(),
                p=milli(moves['start'][i,t,0]),goal=milli(moves['goal'][i,t,0]),
                pred=milli(moves['forecast'][i,t,b,0]),truth=milli(moves['truth'][i,t,b,0]),
                pick=moves['action'][i,t,b,0].tolist()))
    return rows


if __name__=='__main__':
    source = Path(__file__).with_name('viewer.html').read_text()
    rows = json.dumps(data(Path(sys.argv[1])),separators=(',',':'),allow_nan=False)
    Path(sys.argv[2]).write_text(source.replace('/*RECORDS*/[]',rows))
