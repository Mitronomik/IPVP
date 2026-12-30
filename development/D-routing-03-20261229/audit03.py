"""Audit forecast errors, prices, held-out decisions, exact outputs and costs."""
import argparse,csv,gzip,io,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from value03 import Window,restore,sources,world,library,deploy,SERIES,LIVES
from run_value import KINDS,read
from run20 import code


def store(path,payload,write,compressed=False):
    data=payload.encode('utf-8')
    if write:
        with path.open('xb') as f:
            f.write(gzip.compress(data,mtime=0) if compressed else data)
    b=path.read_bytes()
    assert (gzip.decompress(b) if compressed else b)==data


def run(folder,write):
    if not __debug__:
        raise RuntimeError('Assertions required')
    sources()
    z=read(folder)
    summary=json.loads((folder/'summary.json').read_text())
    p=summary['panels'][1]
    books=z['books'].reshape(-1,24)
    assert len({tuple(sorted(x)) for x in books})==324
    print('324 unique unordered libraries')
    b=io.StringIO()
    table=csv.writer(b,lineterminator='\n')
    table.writerow(['series','i','exam','task','type','law','V','cheap','blind','shuffled',
                    'pred_J','pred_S','mse_R','mse_J','mse_S','cost_R','cost_J','cost_S',
                    'strict_R','strict_J','strict_S'])
    c=io.StringIO()
    lines=csv.writer(c,lineterminator='\n')
    lines.writerow(['series','i','eligible','helped','hurt','mse_V','net_V','net_R','net_cheap',
                    'net_blind','net_shuffled','forecast_gain'])
    scores=Window.scores
    calls=[]
    def measured(w,choices):
        calls.append(len(choices))
        return scores(w,choices)
    rows=[]
    overlaps=[]
    for i,seeds in enumerate(z['seeds']):
        s=SERIES[i//LIVES]
        ranker,model=restore(z,i)
        seen={tuple(sorted(k.split('+'))) for key in ('joint_laws','pool_laws')
              for k in z[key][i].ravel() if '+' in k}
        stats=[]
        for e,seed in enumerate(seeds[5:]):
            seed=int(seed)
            book=library(seed)
            trial,recipe=world(seed,book,True)
            assert recipe['hash']==z['hash'][i,e] and book==z['books'][i,5+e].tolist()
            with patch.object(Window,'scores',measured):
                for t,(kind,truth,x,y,target) in enumerate(trial):
                    idx=(i,e,t)
                    ids=z['decision'][idx]
                    av=z['mse'][idx]
                    cost=z['cost'][idx]
                    gain=z['gain'][idx]
                    placebo=z['placebo'][idx]
                    for j,tariff in enumerate((0,.003,.012)):
                        pred=(gain-cost*tariff/1.e6).argmax()
                        control=(placebo-cost*tariff/1.e6).argmax()
                        assert list(ids[j])==[pred,0,1,2,cost.argmin(),gain.argmax(),control]
                    assert np.all(np.diff(cost[ids[:,0]])<=0)
                    m,_,_,_,cheap,blind,shuffle=ids[1]
                    start=len(calls)
                    r,g,cost_obs=deploy(book,x[:48].copy(),y[:48].copy(),ranker,model,.003)
                    assert calls[start:]==[61] and r==m and cost_obs==cost[m]
                    err=np.mean((g.predict(x[64:])-target)**2)
                    assert err==av[m] and np.array_equal(code(g.keys,book),z['active'][idx][m])
                    strict=(len(truth)==2 and set(g.keys)==set(truth) and z['best'][idx][m]-err>=.02)
                    assert strict==z['strict'][idx][m]
                    law=z['laws'][idx]
                    table.writerow([s,i%LIVES,seed,t,KINDS[kind],law,*['RJS'[a] for a in (m,cheap,blind,shuffle)],
                                    *gain[1:],*av,*cost,*map(int,z['strict'][idx])])
                    if kind==1:
                        diff=av[0]-av[1:]
                        forecast=np.mean(diff**2-(gain[1:]-diff)**2)
                        overhead=np.array([14662,0,12288,14662,14662])
                        choices=[m,0,cheap,blind,shuffle]
                        price=av[choices]+.003*(cost[choices]+overhead)/1e6
                        stats.append([av[0]-av.min()>1e-10,av[0]-err>1e-10,
                                      err-av[0]>1e-10,err,*price,forecast])
                        overlaps.append(tuple(sorted(law.split('+'))) in seen)
        a=np.array(stats)
        assert a.shape==(96,10)
        rows.extend(stats)
        lines.writerow([s,i%LIVES,*a[:,:3].sum(0).astype(int),*a[:,3:].mean(0)])
    a=np.array(rows)
    for col,name in enumerate(('V','R','cheap','blind','shuffled'),start=4):
        assert abs(a[:,col].mean()-p['policies'][name]['net_pair'])<1e-12
    assert abs(a[:,-1].mean()-summary['forecast']['mean'])<1e-12
    print('independently checked',len(calls),'isolated V calls x 61 graphs, forecast loss, three tariffs')
    print('seen program pairs',sum(overlaps),'of',len(overlaps))
    print('post hoc net V R cheap blind shuffled on remaining pairs',a[~np.array(overlaps),4:9].mean(0))
    pairs=z['kind']==1
    av=z['mse'][pairs]
    cost=z['cost'][pairs].astype(float)
    ids=z['decision'][pairs]
    ai=ids[:,1,0]
    row=np.arange(len(ai))
    base=av[:,0]
    selected=av[row,ai]
    cheap=av[row,ids[:,1,4]]
    gross=base-selected
    diff=av[:,0,None]-av[:,1:]
    predicted=z['gain'][pairs][:,1:]
    varied=abs(diff)>1.e-10
    print('post hoc nonzero predictions at 1e-10',int((abs(predicted)>1.e-10).sum()),'of',predicted.size)
    print('pair candidate true nonzero differences',int(varied.sum()))
    if varied.any():
        print('forecast MSE and zero MSE on differences alone',
              ((predicted-diff)[varied]**2).mean(),(diff[varied]**2).mean())
    print('price response: changed V at first to middle, first to high',
          (ai!=ids[:,0,0]).sum(),(ids[:,0,0]!=ids[:,2,0]).sum())
    print('middle price relative to cheapest: changed route, improved, worsened',
           (ai!=ids[:,1,4]).sum(),(cheap-selected>1.e-10).sum(),(selected-cheap>1.e-10).sum())
    saving=.003*(cost[:,0]-cost[row,ai]-14662)/1.e6
    print('middle price relative to R: MSE gain, price saving, net',
          gross.mean(),saving.mean(),(saving+gross).mean())
    store(folder.parent/'tasks.csv.gz' ,b.getvalue(),write,True)
    store(folder.parent/'trajectories.csv',c.getvalue(),write)
    print('both CSV tables verified')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    run(a.folder,a.write)
