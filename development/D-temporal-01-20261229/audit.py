"""Read-only check from archives; no imports from the training module or torch."""
import csv
import json
from pathlib import Path
import numpy as np


def sigmoid(z):
    return 1/(1+np.exp(-z))


def forecast(x,w,net):
    def layer(a,key):
        root=net+'/'+key
        return a @ w[root+'.weight'].T + w[root+'.bias']
    if net=='mlp':
        return layer(np.tanh(layer(x.reshape(len(x),36),'1')),'3')
    h=np.zeros((len(x),13 if net=='gru' else 32))
    for row in x.transpose(1,0,2):
        mask=row[:,:4].any(1)
        if net=='gru':
            i,j=[np.split(a @ w['gru/cell.weight_'+key].T+w['gru/cell.bias_'+key],3,1)
                 for a,key in ((row,'ih'),(h,'hh'))]
            keep=sigmoid(i[1]+j[1])
            candidate=np.tanh(i[2]+sigmoid(i[0]+j[0])*j[2])
        else:
            rate=w['ssm/rate'] if net=='ssm' else layer(row,'rate')
            elapsed=np.where(row[:,5:]==0,1,row[:,5:]*7/4)
            keep=np.exp(-np.logaddexp(rate,0)*elapsed)
            candidate=np.tanh(layer(row,'write'))
        h=np.where(mask[:,None],keep*h+(1-keep)*candidate,h)
    if net=='gru':
        return layer(h,'out')
    return layer(np.tanh(layer(h,'out.0')),'out.2')


def windows(obs):
    a=obs%4
    dt=np.zeros(a.shape)
    dt[:,1:]=(np.diff(a.astype(int))+4)/7
    z=np.concatenate((np.eye(4)[a],(obs//4)[:,:,None],dt[:,:,None]),2)
    return np.pad(z,((0,0),(6,0),(0,0)))


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    folder=Path(__file__).parent/'results'
    meta=json.loads((folder/'run.json').read_text())
    with (folder/'metrics.csv').open() as f:
        metrics={(int(r['seed']),r['policy'],r['world']):r for r in csv.DictReader(f)}
    assert len(metrics)==234
    worst=0
    count=0
    for seed in meta['seeds']:
        with np.load(folder/f'weights_{seed}.npz') as raw:
            w={k:v.astype(float) for k,v in raw.items()}
        with np.load(folder/f'test_{seed}.npz') as raw:
            event,signal=[np.unpackbits(raw[k],axis=-1,count=4) for k in ('event','signal')]
            trace=raw['trace']
            err=raw['brier']
        np.testing.assert_array_equal(trace.shape,(13,6,512,12))
        assert np.all(trace[:,:,:,:5]==trace[:,:1,:,:5])
        assert trace.max()<8
        common=trace[meta['policies'].index('random')]
        for i,k in enumerate(meta['policies']):
            ids=trace[i]%4
            origin=common%4 if k.startswith('sham_') else ids
            np.testing.assert_array_equal(trace[i]//4,
                np.take_along_axis(signal,origin[...,None],axis=-1)[...,0])
            hits=np.take_along_axis(event,ids[...,None],axis=-1)[...,0]
            for j,world in enumerate(meta['worlds']):
                row=metrics[seed,k,world]
                v=hits[j,:,5:]
                for field,value in [('post',v.mean()),('late',v[:,3:].mean()),
                                    ('early',v[:,:3].max(1).mean()),('missed',1-v.max(1).mean())]:
                    assert abs(value-float(row[field]))<1e-12
            count+=ids.size
        x=windows(common.reshape(-1,12))
        for i,k in enumerate(meta['networks']):
            check=np.zeros(event.shape[:2])
            for t in range(5,12):
                p=sigmoid(forecast(x[:,t:t+6],w,k)).reshape(6,512,4)
                check+=((p-(.03+.77*event[:,:,t]))**2).mean(-1)/7
            worst=max(worst,float(np.max(np.abs(check-err[i,0]))))
    print('Checks on action, observation and paired histories:',count)
    print('Recomputed post, late, early, missed for all policy-world rows:',len(metrics))
    print('Float64 vs original six-record error, max abs difference',worst)
    assert worst<1e-6
    print('OK')


if __name__=='__main__':
    main()
