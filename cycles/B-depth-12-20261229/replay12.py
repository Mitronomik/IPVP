"""Reconstruct B-depth-12 from earlier kernels without fitting a selector."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import depth12 as e
import episodes as prior  # B-depth-11's independent case decoder

GRID = np.array([0]+[v for i in range(1,51) for v in (i,-i)])/500


def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-10)


def read(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def fit(score,reward,grid=GRID):
    table = np.array([np.where(score>v,reward,0).sum(1) for v in grid])
    return grid[np.argmax(table,0)]


def totals(row,threshold,force,n):
    part = row['score'][:,:n]
    mask = np.ones_like(part,dtype=bool) if force else part>threshold[:,None]
    chosen = row['forced'][:,:n]*mask
    proposal = np.take_along_axis(row['p'][:,:n],chosen[...,None],axis=-1)[...,0]
    mse = ((proposal.astype(float)-row['y'][:,:n])**2).sum(1)
    cost = ((mask.astype(int)+(chosen==3))*row['price'][:,:n]).sum(1)
    return np.column_stack((mse,cost,mask.sum(1)*.01*60/288,mask.sum(1)))


def histories(data,index,world,weights,b,number):
    n = data['x'].shape[1]
    h = hashlib.sha256()
    past = []
    features,edges,profile = [],[],[]
    for i,w in enumerate(('base',world)):
        record,summary = prior.record(number+i,w,n,64,*weights,b,h)
        past.append(record)
        features.append(summary)
        freq = record['paid'].sum(1)
        mode = np.argmax([(record['price']==t).sum(1) for t in (.005,.030,.080)],axis=0)
        edges.extend([freq==0,freq==64])
        profile.extend([mode,np.minimum(3,freq//16)])
    assert h.hexdigest()==data['past_digest'][index]
    r = past[1]
    gain = np.where(r['paid'],r['gain'],0)
    free = fit(r['score'],gain,np.sort(GRID[GRID>=b]))
    equal(free,data['free'][index])
    equal(r['score'],data['recent_score'][index])
    equal(gain,data['recent_paid_delta'][index])
    equal(np.column_stack([*features,free-b]),data['x'][index])
    equal(data['edges'][index],np.column_stack(edges))
    equal(data['profile'][index],np.column_stack(profile))
    return past,free


def future(data,index,world,weights,b,free,number,r):
    n = len(free)
    h = hashlib.sha256()
    first,_ = prior.record(number+2+2*r,world,n,128,*weights,b,h)
    later,_ = prior.record(number+3+2*r,world,n,4096,*weights,b,h)
    assert h.hexdigest()==data['digest'][index,r]
    fitted = fit(first['score'],first['gain'])
    equal(data['paid'][index,:,r],fitted)
    equal(data['probe_score'][index,:,r],first['score'])
    equal(data['probe_delta'][index,:,r],first['gain'])
    for a,v in enumerate((np.full(n,b),free,fitted)):
        stats = np.stack((totals(first,v,a==2,128),totals(later,v,False,128),
                          totals(later,v,False,4096)),axis=1)
        equal(stats,data['totals'][index,:,r,a])
    return first,later


def line(path,s,mode=None,world=None,copy=0,output=None):
    core,systems,b,meta = e.old.load(s-2000)
    model = read(path/f'model{s}.npz')
    for key,value in meta.items():
        assert value==model[key]
    assert b==model['global_bias']
    count = 0
    for j,key in enumerate(('train','cal','line')):
        if mode and mode!=key:
            continue
        data = read(path/f'{key}{s}.npz')
        if j==2:
            for name,v in read(path/f'lock{s}.npz').items():
                np.testing.assert_array_equal(v,data[name])
            data.update(read(path/f'probes{s}.npz'))
        for i,w in enumerate(e.WORLDS[:3 if j==2 else 2]):
            if world and world!=w:
                continue
            number = s*1000+j*100+i*10
            assert data['source'][i]==number
            past,f = histories(data,i,w,(core,systems),b,number)
            count += len(f)*128
            for r in range(3 if j==2 else 1):
                if output and copy!=r:
                    continue
                q,t = future(data,i,w,(core,systems),b,f,number,r)
                count += len(f)*4224
                if output:
                    records = {tag+'_'+key:v for tag,group in zip(('past','recent','probe','future'),
                               [*past,q,t]) for key,v in group.items()}
                    with output.open('xb') as dest:
                        np.savez_compressed(dest,**records,b=b,free=f,paid=data['paid'][i,:,r])
    return count


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--seed',type=int,choices=e.SEEDS)
    p.add_argument('--mode',choices=('train','cal','line'),default='line')
    p.add_argument('--world',choices=e.WORLDS,default='held')
    p.add_argument('--copy',type=int,choices=(0,1,2),default=0)
    p.add_argument('--output',type=Path)
    a = p.parse_args()
    e.old.d5.prev.setup()
    if a.output:
        if not a.seed or (a.mode!='line' and (a.copy or a.world=='mix')):
            p.error('Choose an existing line, world and copy')
        line(a.folder,a.seed,a.mode,a.world,a.copy,a.output)
    else:
        cases = 0
        for s in e.SEEDS if not a.seed else (a.seed,):
            cases += line(a.folder,s)
            print(s,'histories, totals and event digests match',flush=True)
        print(cases,'cases verified across training, calibration and evaluation')

