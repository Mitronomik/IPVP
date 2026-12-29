"""Exploratory label agreement and symmetric decision decomposition, after locking code."""
from pathlib import Path
from itertools import permutations
import argparse
import csv
import io
import json
import time
import zipfile

import numpy as np
from route11 import (v, files, SERIES, LIVES, KINDS, OVER, MODES, take, EPS,
                     verify_sources, reporter)


def compare(z,i,library):
    position = (i,library)
    seed = int(z['seeds'][i,5+library])
    book = v.library(seed)
    stream,meta = v.world(seed,book,True)
    assert z['inputs'][i,5+library].tobytes().hex()==meta['hash']
    records = []
    for t,(kind,_,x,y,target) in enumerate(stream):
        key = (*position,t)
        proposed,base = z['decision'][key][8:10]
        if kind!=1 or proposed==base:
            continue
        w = v.Window(book,x[:48].copy(),y[:48].copy())
        graphs = [w.search(z['ids'][key][j].tolist())[0] for j in (base,proposed)]
        old,new = v.query(graphs,(x[48:64],y[48:64]))
        a,b = [np.mean((g.predict(x[64:])-target)**2) for g in graphs]
        assert a==z['mse'][key][base] and b==z['mse'][key][proposed]
        records.append([seed,t,base,proposed,old,new,a,b])
    return records


def write_or_check(path,text,write):
    if write:
        with path.open('x') as out:
            out.write(text)
    assert path.read_text()==text


def distribution(gap):
    def label(x):
        return np.select([x>EPS,x< -EPS],[1,-1],default=0)
    train = gap[:,5]-gap[:,4]
    test = gap[:,7]-gap[:,6]
    common = (label(train)!=0)&(label(test)!=0)
    capped_error = np.minimum(abs(train),.1)-np.minimum(abs(test),.1)
    return dict(n=len(train), common=int(common.sum()),
                same_change=int(((label(train)==0)==(label(test)==0)).sum()),
                opposite=int((label(train)*label(test)<0).sum()),
                cross_table=[[int(((label(train)==u)&(label(test)==t)).sum()) for t in (-1,0,1)]
                             for u in (-1,0,1)],
                size_MAE=float(np.mean(abs(capped_error[common]))) if common.any() else None,
                size16_mean=float(np.minimum(abs(train[common]),.1).mean()) if common.any() else None,
                size128_mean=float(np.minimum(abs(test[common]),.1).mean()) if common.any() else None)


def decomposition(loss):
    # All factorial combinations use the same search price model and the same overhead.
    methods = ('PQM','QM','PM','PQ','P','Q','M','')
    cost = {frozenset(key):loss[:,i] for i,key in enumerate(methods)}
    parts = {k:np.zeros(len(loss)) for k in 'PQM'}
    values = {}
    report = reporter(len(loss))
    for perm in permutations('PQM'):
        previous = frozenset()
        for k in perm:
            current = previous|{k}
            contribution = cost[previous]-cost[current]
            parts[k] += contribution/6.
            values[k+'_after_'+(''.join(sorted(previous)) or 'none')] = report(contribution)
            previous = current
    np.testing.assert_allclose(sum(parts.values()),loss[:,7]-loss[:,0],rtol=0.,atol=1.e-14)
    return dict(average={k:report(u) for k,u in parts.items()},components=values,
                total=report(loss[:,7]-loss[:,0]))


def diagnostics(folder,write,follow):
    verify_sources()
    all_rows = {k:[] for k in SERIES}
    rows = []
    for s,off,path in files(folder):
        if follow:
            for _ in range(900):
                if path.exists() and zipfile.is_zipfile(path):
                    break
                time.sleep(.5)
        with np.load(path,allow_pickle=False) as archive:
            z = dict(archive)
        for i,kinds in enumerate(z['kind']):
            for lib in range(4):
                all_rows[s].extend(compare(z,i,lib))
            pair = kinds==1
            plans = z['decision'][i][pair][:,:8]
            error = np.take_along_axis(z['mse'][i][pair],plans,axis=1)
            price = np.take_along_axis(z['cost'][i][pair],plans,axis=1)
            rows.append((error+.003*(price+OVER[:8])/1.e6).mean(0))
    assert len(rows)==3*LIVES
    ans = dict(labels=distribution(np.array(sum(all_rows.values(),[]))),
               symmetric=decomposition(np.array(rows)))
    if follow:
        for _ in range(900):
            if (folder/'summary.json').exists():
                time.sleep(.5)
                break
            time.sleep(.5)
    main = json.loads((folder/'summary.json').read_text())
    assert sum(main['outcomes'].values())==ans['labels']['n']
    assert abs(ans['symmetric']['total']['mean']-main['gains']['static']['mean'])<1.e-14
    for series,out in all_rows.items():
        dest = io.StringIO()
        table = csv.writer(dest,lineterminator='\n')
        table.writerow(['seed','window','V','H','V_16','H_16','V_128','H_128'])
        table.writerows(out)
        write_or_check(folder.parent/f'labels_{series}.csv',dest.getvalue(),write)
    write_or_check(folder.parent/'diagnostics.json',json.dumps(ans,indent=2,allow_nan=False)+'\n',write)
    print(ans['labels'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--write',action='store_true')
    p.add_argument('--follow',action='store_true')
    args = p.parse_args()
    diagnostics(args.folder,args.write,args.follow)
