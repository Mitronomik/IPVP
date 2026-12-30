"""Decode all raw events from their source keys and verify correlated archive and probe logs."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import depth14 as e
import replay12 as prior


def load_pair(folder,seed):
    lock = prior.read(folder/f'lock{seed}.npz')
    results = prior.read(folder/f'line{seed}.npz')
    assert set(results)=={'totals','paid','digest'}
    assert not (lock.keys() & results.keys())
    datasets = []
    for name in ('train','cal'):
        datasets.append({k[len(name)+1:]:v for k,v in lock.items() if k.startswith(name+'_')})
    return lock,[*datasets,dict(**lock,**results)]


def logs(source,part,row,modes):
    valid = row['paid'] if part==0 else np.ones(row['gain'].shape,bool)
    result = []
    for i in range(modes):
        rng = np.random.default_rng([source,13,part+(10 if i==2 else 0)])
        data = np.where(valid,row['gain'],0)
        for j in range(len(data)):
            indices = np.nonzero(valid[j])[0]
            if i==0:
                continue
            if i==2:
                indices = indices[rng.permutation(len(indices))[:len(indices)//2]]
            data[j,indices] = rng.permutation(data[j,indices])
        result.append(data)
    return np.stack(result,axis=1)


def correlations(recent,records):
    result = np.zeros((*records.shape[:2],2))
    for k,mask in enumerate(recent['paid']):
        x = recent['score'][k,mask]
        for c,rewards in enumerate(records[k]):
            y = rewards[mask]
            if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:
                result[k,c,1] = 1.
            else:
                result[k,c,0] = np.corrcoef(x,y)[0,1]
    return result


def line(path,s,mode=None,world=None,copy=0,output=None):
    lock,sets = load_pair(path,s)
    core,controller,b,meta = e.engine.load(s%900000-4000)
    for k,v in meta.items():
        assert lock[k]==v
    assert lock['global_bias']==b
    cases = 0
    for j,key in enumerate(('train','cal','line')):
        if mode and mode!=key:
            continue
        data = sets[j]
        for i,w in enumerate(('base','held')):
            if world and world!=w:
                continue
            u = s*1000+j*100+i*10
            assert data['source'][i]==u
            past,f = prior.histories(data,i,w,(core,controller),b,u)
            n = len(f)
            modes = 3 if j==2 else 2
            history = logs(u,0,past[1],modes)
            prior.equal(correlations(past[1],history),data['signal'][i])
            cases += n*128
            for r in range(3 if j==2 else 1):
                if output and copy!=r:
                    continue
                h = hashlib.sha256()
                first,_ = prior.prior.record(u+2+2*r,w,n,128,core,controller,b,h)
                later,_ = prior.prior.record(u+3+2*r,w,n,4096,core,controller,b,h)
                assert h.hexdigest()==data['digest'][i,r]
                probed = logs(u,1+r,first,modes)
                probes = [prior.fit(first['score'],probed[:,c]) for c in range(modes)]
                prior.equal(np.column_stack(probes),data['paid'][i,:,r])
                for action,v in enumerate([np.full(n,b),f,*probes]):
                    alt = np.stack((prior.totals(first,v,action>=2,128),prior.totals(later,v,False,128),
                                    prior.totals(later,v,False,4096)),axis=1)
                    prior.equal(alt,data['totals'][i,:,r,action])
                cases += n*4224
                if output:
                    records = {tag+'_'+key:v for tag,group in zip(('past','recent','probe','future'),
                               [*past,first,later]) for key,v in group.items()}
                    with output.open('xb') as dest:
                        np.savez_compressed(dest,**records,b=b,free=f,paid=data['paid'][i,:,r],
                                            archive_log=history,probe_log=probed,
                                            tariffs=e.PRICES,archive_selection=data['a'][i],
                                            package_resource_cost=first['cost'].sum(1)[:,None]*e.PRICES)
    return cases


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--seed',type=int,choices=e.SEEDS)
    p.add_argument('--mode',choices=('train','cal','line'),default='line')
    p.add_argument('--world',choices=e.old.WORLDS,default='held')
    p.add_argument('--copy',type=int,choices=(0,1,2),default=0)
    p.add_argument('--output',type=Path)
    a = p.parse_args()
    e.engine.d5.prev.setup()
    if a.output:
        if not a.seed or (a.mode!='line' and a.copy):
            p.error('Choose an existing line, world and copy')
        line(a.folder,a.seed,a.mode,a.world,a.copy,a.output)
    else:
        cases = 0
        for s in e.SEEDS if not a.seed else (a.seed,):
            cases += line(a.folder,s)
            print(s,'histories, journal links, thresholds, totals and event digests match',flush=True)
        print(cases,'cases verified across training, calibration and evaluation')

