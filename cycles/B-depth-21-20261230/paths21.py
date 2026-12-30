"""Descriptive analysis after inspecting the primary results, derived solely from NPZ."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from audit21 import panel,utility


def summarize(d,w,name):
    a = d['action']
    path = utility(d['ledger'],a)
    book = utility(d['book'],np.arange(5))
    valid = d['width'][:,:,0]<9
    truth = book[...,1:3]-book[...,3:5]
    full = a[:,:,0]
    grow = full>=3
    r = np.cumsum(grow,axis=1)
    first = grow&(r==1)
    before = r==0
    later = ~(before|first)
    # The first choice of expansion is the first possible disagreement between these two paths.
    np.testing.assert_array_equal(full[before],a[:,:,2][before])
    np.testing.assert_array_equal(d['after'][:,:,0][before],d['after'][:,:,2][before])
    np.testing.assert_array_equal(d['x'][:,:,0][first],d['x'][:,:,2][first])
    gap = path[:,:,0]-path[:,:,2]
    assert (gap[before]==0).all()
    loss = {}
    for key,mask in [('first',first),('later',later)]:
        loss[key] = dict(events=int(mask.sum()),contribution=float(gap[mask].sum()/gap.size),
                         harmed=int((gap[mask]>0).sum()),helped=int((gap[mask]<0).sum()))
    assert np.isclose(gap.mean(),sum(v['contribution'] for v in loss.values()))
    scores = d['forecast'][:,:,0,0,2:]
    counts = {}
    for j,key in enumerate(('archive','fresh')):
        pos = valid&(truth[...,j]>0)
        predicted = valid&(scores[...,j]>0)
        counts[key] = dict(actual=int(pos.sum()),forecast=int(predicted.sum()),
                           both=int((predicted&pos).sum()),picked=int((full==j+3).sum()),
                           picked_improved=int((pos&(full==j+3)).sum()))
    oracle = np.nanargmin(book,axis=-1)
    for i,t in np.ndindex(full.shape):
        w.writerow([name,*d['seeds'][i],t,d['width'][i,t,0],d['archive'][i,t,0],full[i,t],oracle[i,t],
                    *scores[i,t],*(truth[i,t] if valid[i,t] else ['','']),*book[i,t,:3],
                    *(book[i,t,3:] if valid[i,t] else ['','']),*path[i,t],int(first[i,t]),int(later[i,t])])
    return dict(counts=counts,gap=loss)


def main(root,out):
    info = {}
    with (out/'choices.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('panel seed line t width archive action best pred_GR pred_GN effect_GR effect_GN J_K J_R J_N J_GR J_GN full nograph nogrow always_N always_R always_K first_growth later'.split())
        for name,base in [('test',213101),('confirm',213201)]:
            info[name] = summarize(panel(root,base),w,name)
    (out/'paths.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
