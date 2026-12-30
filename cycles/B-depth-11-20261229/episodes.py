"""Reconstruct raw cases and potential forecasts in the exact original batch shapes.
This uses frozen earlier models and the recorded event digest, without training.
A named line exports one world as an NPZ archive when --output is provided.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
import depth11 as e


def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-11)


def draw(seed,n,world):
    def make(stage,n):
        return e.d10.d9.observations(seed,stage,n)
    x,y,k,fresh = make(13 if world=='held' else 11,n)
    if world=='mix':
        held = np.random.default_rng([seed,92]).integers(0,2,n)==1
        for a,b in zip((x,y,k,fresh),make(13,int(held.sum()))):
            a[held] = b
    return x,y,k,fresh


def record(seed,world,size,steps,model,transform,threshold,sha):
    n = size*steps
    x,y,k,fresh = draw(seed,n,world)
    price = np.random.default_rng([seed,91]).choice([.005,.030,.080],n)
    pred = e.d5.forecast(model,x,k,fresh)
    features = e.d5.before(x,pred[:,0],k,price)
    split = transform[0](features).numpy()
    score = split[:,0].astype(float)
    pay = score>threshold
    first = (1+(split[:,1]<0)).astype('int8')
    ix = np.arange(n)
    later = e.d5.after(features,pred[:,0],first,pred[ix,first])
    both = transform[1](later).numpy().ravel()>0
    forced = np.where(both,3,first)
    skip_error = (pred[:,0].astype(float)-y)**2
    new_error = (pred[ix,forced].astype(float)-y)**2
    chosen = np.where(pay,new_error,skip_error)
    correct = np.where(chosen==.25,.5,(chosen<.25).astype(float))
    cost = price*(1+both.astype(int))
    saved = skip_error-new_error
    gain = saved-cost-.010*4*15/288
    block = [score,pay,skip_error,chosen,correct,cost,gain,saved]
    for v in block:
        sha.update(v.tobytes())
    def frame(v):
        return v.reshape(size,steps,*v.shape[1:])
    detail = dict(x=x,y=y,offer=k,fresh=fresh,p=pred,price=price,score=score,first=first,
                  forced=forced.astype('int8'),paid=pay,gain=gain)
    prefix = np.stack((frame(score).mean(1),frame(score).std(1),frame(pay).mean(1),
                       frame(skip_error).mean(1),frame(chosen).mean(1),
                       frame(cost*pay).mean(1),frame(correct).mean(1)),axis=1)
    return {k:frame(v) for k,v in detail.items()},prefix


def replay(root,seed,mode,world,output):
    assert seed in e.SEEDS
    if mode=='train' and world=='mix':
        raise ValueError('No mixed training environment')
    count = 96 if mode=='train' else 48
    source = 1000*seed+100*(mode=='test')+10*e.WORLDS.index(world)
    model,transform,bias,meta = e.load(seed-1000)
    idx = e.WORLDS.index(world)
    with np.load(root/f'train{seed}.npz',allow_pickle=False) as t:
        for key,value in meta.items():
            assert t[key]==value
    stem = 'train' if mode=='train' else 'line'
    with np.load(root/f'{stem}{seed}.npz',allow_pickle=False) as z:
        a = {k:z[k] for k in z}
    digest = hashlib.sha256()
    cases,parts = {},[]
    for i,(tag,n) in enumerate(zip(('past','recent','probe','future'),(64,64,128,4096))):
        record_data,prefix = record(source+i,world if i else 'base',count,n,model,
                                    transform,bias,digest)
        if i<2:
            parts.append(prefix)
        elif i==2:
            new = e.refit(record_data['score'],record_data['gain'])
            equal(new,a['bias'][idx])
            assert bias==a['global_bias']
            equal((~record_data['paid']*record_data['gain']).sum(1),a['probe'][idx])
            if mode=='test':
                with np.load(root/f'probes{seed}.npz',allow_pickle=False) as probes:
                    equal(record_data['score'],probes['score'][idx])
                    equal(record_data['gain'],probes['delta'][idx])
        else:
            alt = (record_data['score']>new[:,None])
            val = (alt.astype(int)-record_data['paid'])*record_data['gain']
            equal(np.column_stack((val[:,:128].sum(1),val.sum(1))),a['future'][idx])
            record_data['updated_paid'] = alt
        if output is not None:
            cases.update({tag+'_'+key:v for key,v in record_data.items()})
    equal(np.column_stack(parts),a['x'][idx])
    assert digest.hexdigest()==a['fingerprint'][idx]
    if output is not None:
        with output.open('xb') as f:
            np.savez_compressed(f,seed=seed,mode=mode,world=world,global_bias=bias,bias=new,**cases)
    return count*4352


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--seed',type=int,choices=e.SEEDS)
    p.add_argument('--world',choices=e.WORLDS,default='held')
    p.add_argument('--phase',choices=('train','test'),default='test')
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    e.d5.prev.setup()
    if args.seed is None:
        if args.output is not None:
            p.error('Choose one set with --seed for output')
        total = 0
        for seed in e.SEEDS:
            for mode in ('train','test'):
                for world in e.WORLDS[:2] if mode=='train' else e.WORLDS:
                    total += replay(args.folder,seed,mode,world,None)
            print(seed,'all five event digests matched',flush=True)
        print(total,'cases reconstructed across training and evaluation')
    else:
        print(replay(args.folder,args.seed,args.phase,args.world,args.output),'cases reconstructed')


if __name__=='__main__':
    main()
