"""Re-evaluate policy choices, forecast scores, cost, data lineage and deployment."""
import argparse,csv,gzip,io,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from route4 import v,deploy,restore,read,verify_sources,SERIES,LIVES,KINDS,MODES
from run20 import code


def save(path,values,write,compress=False):
    data=values.encode('utf-8')
    if write:
        with path.open('xb') as f:
            f.write(gzip.compress(data,mtime=0) if compress else data)
    b=path.read_bytes()
    assert (gzip.decompress(b) if compress else b)==data


def run(folder,write):
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_sources()
    z=read(folder)
    summary=json.loads((folder/'summary.json').read_text())
    books=z['books'].reshape(-1,24)
    print('Number of unique unordered libraries',len({tuple(sorted(x)) for x in books}))
    # Regression on d is identical to subtraction before clipping the magnitudes.
    np.testing.assert_allclose(z['split'][:,:,[0,4]]-z['split'][:,:,[1,5]],
                               z['weights'][:,:,:2],rtol=0,atol=1.e-12)
    print('Unclipped regression identity passed')
    for key in ('heads','prior','placebo'):
        h=z[key]
        assert (h>=0).all() and (h[...,:2]<=.1).all()
        assert (h[...,2:].sum(-1)<=1+1e-14).all()
    rows=io.StringIO()
    table=csv.writer(rows,lineterminator='\n')
    table.writerow(['series','i','exam','task','type','law',*MODES,
        *[m+'_'+q for m in 'JS' for q in ['benefit','harm','p_benefit','p_harm']],
        'mse_R','mse_J','mse_S','cost_R','cost_J','cost_S','strict_R','strict_J','strict_S'])
    agg=io.StringIO()
    lines=csv.writer(agg,lineterminator='\n')
    lines.writerow(['series','i','eligible','danger','helped','hurt','strict_D',
                    'mse_D',*['net_'+x for x in MODES],'brier_benefit','brier_harm'])
    scores=v.Window.scores
    calls=[]
    def measured(w,choices):
        calls.append(len(choices))
        return scores(w,choices)
    stats=[]
    seen=[]
    for i,seeds in enumerate(z['seeds']):
        s=SERIES[i//LIVES]
        ranker,model=restore(z,i)
        prior={tuple(sorted(k.split('+'))) for key in ('joint_laws','pool_laws')
               for k in z[key][i].ravel() if '+' in k}
        trial=[]
        for e,seed in enumerate(seeds[5:]):
            seed=int(seed)
            book=v.library(seed)
            data,recipe=v.world(seed,book,True)
            assert recipe['hash']==z['hash'][i,e] and book==z['books'][i,5+e].tolist()
            with patch.object(v.Window,'scores',measured):
                for t,(kind,truth,x,y,target) in enumerate(data):
                    key=(i,e,t)
                    ids=z['decision'][key]
                    h=z['heads'][key]
                    g=z['placebo'][key]
                    mse=z['mse'][key]
                    cost=z['cost'][key]
                    gain=z['gain'][key]
                    for j,rate in enumerate([0.,.003,.012]):
                        price=cost*rate/1.e6
                        def choose(score):
                            return np.argmax(np.r_[0.,score]-price)
                        assert ids[j].tolist()==[choose(h[:,0]-h[:,1]),(gain-price).argmax(),
                          0,1,2,cost.argmin(),choose(g[:,0]-g[:,1]),choose(h[:,0]),choose(-h[:,1])]
                    before=len(calls)
                    r,graph,c=deploy(book,x[:48].copy(),y[:48].copy(),ranker,model,.003)
                    assert calls[before:]==[61] and r==ids[1,0] and c==cost[r]
                    err=np.mean((graph.predict(x[64:])-target)**2)
                    assert err==mse[r] and np.array_equal(code(graph.keys,book),z['active'][key][r])
                    strict=(len(truth)==2 and set(graph.keys)==set(truth) and z['best'][key][r]-err>=.02)
                    assert strict==z['strict'][key][r]
                    law=z['laws'][key]
                    table.writerow([s,i%LIVES,seed,t,KINDS[kind],law,*['RJS'[a] for a in ids[1]],
                                   *h.ravel(),*mse,*cost,*map(int,z['strict'][key])])
                    if kind==1:
                        diff=mse[0]-mse[1:]
                        overhead=np.array([14860,14662,0,12288,12288,12288,14860,14662,14662])
                        price=mse[ids[1]]+.003*(cost[ids[1]]+overhead)/1e6
                        brier=[np.mean((h[:,2]-(diff>1e-10))**2),np.mean((h[:,3]-(diff< -1e-10))**2)]
                        trial.append([diff.max()>1e-10,diff.min()< -1e-10,mse[0]-err>1e-10,
                             err-mse[0]>1e-10,strict,err,*price,*brier])
                        seen.append(tuple(sorted(law.split('+'))) in prior)
        a=np.array(trial)
        assert a.shape==(96,17)
        lines.writerow([s,i%LIVES,*a[:,:5].sum(0).astype(int),*a[:,5:].mean(0)])
        stats.extend(trial)
    a=np.array(stats)
    assert a.shape==(3456,17)
    assert len(calls)==10368
    for j,key in enumerate(('benefit','harm')):
        assert abs(a[:,15+j].mean()-summary['signs'][key]['brier']['D'])<1e-13
    for col,name in enumerate(MODES,start=6):
        assert abs(a[:,col].mean()-summary['panels'][1]['policies'][name]['net_pair'])<1e-12
    print('Checked 10 368 isolated decisions with 61 graphs, Brier scores and value at three tariffs')
    print('Repeated pairs of program strings',sum(seen),'of',len(seen))
    keep=~np.array(seen)
    print('Post hoc losses on remaining',int(keep.sum()),'pairs in policy order',a[keep,6:15].mean(0))
    save(folder.parent/'tasks.csv.gz',rows.getvalue(),write,True)
    save(folder.parent/'trajectories.csv',agg.getvalue(),write)
    print('Both tables verified')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    run(args.folder,args.write)
