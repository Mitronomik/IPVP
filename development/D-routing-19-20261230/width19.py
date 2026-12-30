"""Descriptive comparisons requested after unblinding. No refitting or tests."""
import csv
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np


def write_csv(name,rows):
    with name.open('x',newline='') as dest:
        f=csv.DictWriter(dest,fieldnames=rows[0].keys(),lineterminator='\n')
        f.writeheader()
        f.writerows(rows)


def review(root,out,folder):
    for filename in ['cal.npz','cal-graph.npz']:
        print(filename,sha256((root/filename).read_bytes()).hexdigest())
    with np.load(root/'cal.npz',allow_pickle=False) as data, \
         np.load(root/'cal-graph.npz',allow_pickle=False) as graph:
        a=data['panel_act']
        widths=np.rint(graph['x'][...,0]*12).astype(int)
        p=data['panel']
        loss=(.8*p[...,0]+.2*p[...,1]+.0000000005*p[...,2]).mean(-1)
    i,j=np.indices(a.shape)
    value=loss[:,:,0,0]-loss[i,j,1,np.maximum(a,0)]
    assert np.array_equal(widths<9,a>=0)
    base={n:float(value[widths==n].mean()) for n in (3,6)}
    print('Calibration panel',[(n,int((widths==n).sum()),base[n]) for n in base])
    rows,cases=[],[]
    with np.load(out/'paired.npz',allow_pickle=False) as d:
        for part in ('test','confirm'):
            v={k[len(part)+1:]:d[k] for k in d.files if k.startswith(part+'_')}
            m=v['predictions'][...,1].mean(-1)
            u=v['width']
            actual=v['value_F']
            simple=np.where(u==3,base[3],base[6])
            for group in ('all',3,6):
                mask=v['available'] if group=='all' else u==group
                def mse(y):
                    return float(np.mean((actual-y)[mask]**2)) if mask.any() else None
                rows.append(dict(sample=part,width=group,available=int(mask.sum()),
                                 paid=int((v['paid'] & mask).sum()),zero_mse=mse(0.),
                                 width_mse=mse(simple),ensemble_mse=mse(m)))
            for i,j in np.ndindex(u.shape):
                valid=bool(v['available'][i,j])
                cases.append(dict(sample=part,series=v['ids'][i,0],line=v['ids'][i,1],
                                  decision=j+1,width=int(u[i,j]),available=int(valid),paid=int(v['paid'][i,j]),
                                  prior=int(v['prior'][i,j]),post=int(v['post'][i,j]),
                                  calibrated_width=base.get(int(u[i,j])),
                                  forecast=m[i,j] if valid else None,
                                  robust=v['scores'][i,j,2] if valid else None,
                                  actual_vs_F=actual[i,j] if valid else None,
                                  actual_vs_prior=v['value'][i,j] if valid else None,
                                  revision=v['revision'][i,j] if valid else None,
                                  inheritance=v['carry'][i,j] if valid else None))
    write_csv(folder/'width.csv',rows)
    write_csv(folder/'cases.csv',cases)
    print(len(cases),'decisions exported. Error denominators here count eligible decisions.')


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B width19.py LIFE_RESULTS OWN_RESULTS EXISTING_OUTPUT_DIR')
    review(*map(Path,sys.argv[1:]))
