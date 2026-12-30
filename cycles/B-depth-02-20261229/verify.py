"""Audit closed-loop decisions one tick at a time, independently reconstruct scores."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
import depth2 as d


def restore(a,mode):
    pair=[]
    for i,net in enumerate([d.mlp(14,1),d.mlp(13,3)]):
        net.load_state_dict({k:torch.tensor(a[f'{mode}_stage{i+1}_{k}']) for k in net.state_dict()})
        pair.append(net.eval().requires_grad_(False))
    return pair


def manual_history(past,n):
    if not past:
        return np.zeros((n,4),dtype=np.float32)
    cols=[]
    for span in (4,12):
        cols.extend((np.mean(past[-span:],axis=0),np.full(n,min(len(past),span)/span)))
    return np.column_stack(cols).astype(np.float32)


def one_at_a_time(core,pair,a,mode):
    name='independent' if mode=='iid' else 'main'
    x,p,y=a[name+'_x'],a[name+'_p'],a[mode+'_y']
    ids=a[mode+'_choices']
    n=len(x)
    past=[]
    for t in range(80):
        snap=x[:,t,:]
        h=manual_history(past,n)
        decisions,once,used=d.act(core,pair,snap,h,'seq')
        np.testing.assert_array_equal(decisions,ids[:,t,0],err_msg=f'{mode} {t}')
        np.testing.assert_array_equal(once,ids[:,t,1])
        np.testing.assert_allclose(used,a[mode+'_actual'][:,t],rtol=0,atol=2e-6)
        # Reveal the outcome only after the actual decision matches.
        past.append(.25-(p[:,t,0].astype(float)-y[:,t])**2)


def direct_rules(a,mode):
    name='independent' if mode=='iid' else 'main'
    x,p,y=a[name+'_x'],a[name+'_p'],a[mode+'_y']
    ids=a[mode+'_choices']
    f0=d.histories(p[...,0],y)
    def layer(f,head,j):
        return f@a[head+str(j)+'.weight'].T+a[head+str(j)+'.bias']
    def model(f,head):
        return layer(np.tanh(layer(f,head,0)),head,2)
    for arm,k in [('seq',0),('masked',2),('nohist',3),('sham',4)]:
        h=d.histories(p[...,0],a['never_y']) if arm=='sham' and mode!='iid' else f0
        if arm=='nohist':
            h=np.zeros_like(f0)
        z=np.dstack((abs(x[...,:8]).astype(float)/7,2*abs(p[...,0]-.5),h))
        z2=np.dstack((z,np.zeros(y.shape) if arm=='masked' else 2*abs(p[...,1]-.5)))
        mod='seq' if arm=='sham' else arm
        first=model(z,mod+'_stage2_')
        second=model(z2,mod+'_stage1_')[...,0]
        computed=np.where(first[...,0]<=0,0,np.where(second<=0,1,2))
        # Values at FP32 rounding boundaries are checked using exact Torch replay.
        away=(abs(first[...,0])>2e-6)&(abs(second)>2e-6)
        np.testing.assert_array_equal(computed[away],ids[...,k][away])
        if arm=='seq':
            gains=np.dstack((np.zeros(y.shape),first[...,1:]))
            gap=np.diff(np.sort(gains,axis=2),axis=2)[...,1]
            np.testing.assert_array_equal(gains.argmax(2)[gap>2e-6],ids[...,1][gap>2e-6])
    fixed,j,cut,t1,t2=a['calibration']
    use=(f0[...,int(j)]>=cut)&(abs(p[...,0]-.5)<=t1)
    pred=np.where(use,np.where(abs(p[...,1]-.5)<=t2,2,1),0)
    np.testing.assert_array_equal(pred,ids[...,5])
    for k,i in enumerate((fixed,0,1,2)):
        np.testing.assert_array_equal(ids[...,6+k],i)


def recompute(seed,a,mode,records):
    name='independent' if mode=='iid' else 'main'
    p,y=a[name+'_p'].astype(float),a[mode+'_y']
    ids=a[mode+'_choices']
    outcomes=.25-(p-y[...,None])**2-.01*d.K
    cuts=a[name+'_cuts'].astype(int)
    start,end=cuts[:,0],cuts[:,1]
    lo={'all':np.zeros(len(y),int),'pre':start-8,'loss0':start,'loss':start+8,'back0':end,'back':end+8}
    for i,key in enumerate(d.ARMS):
        if key=='random':
            r=d.rng(seed,22 if mode=='iid' else 21)
            orders=np.stack([r.permuted(ids[...,0],axis=1) for _ in range(64)])
            assert np.all(np.sort(orders,axis=-1)==np.sort(ids[...,0],axis=1))
            cost=d.K[orders].mean(0)
            net=outcomes[np.arange(len(y))[:,None],np.arange(80),orders].mean(0)
        else:
            cost=d.K[ids[...,i]]
            net=outcomes[np.arange(len(y))[:,None],np.arange(80),ids[...,i]]
        for k,beg in lo.items():
            idx=beg[:,None]+np.arange(80 if k=='all' else 8)
            row=records[mode,key,k]
            for field,values in (('depth',cost),('net',net)):
                result=values[np.arange(len(y))[:,None],idx].mean()
                np.testing.assert_allclose(result,float(row[field]),atol=1e-10,rtol=0)


def verify(path,retrain):
    d.prev.setup()
    with (path/'windows.csv').open() as f:
        rows=list(csv.DictReader(f))
    with (path/'lines.csv').open() as f:
        lines=list(csv.DictReader(f))
    assert len(rows)==len(d.SEEDS)*4*11*6 and len(lines)==len(d.SEEDS)
    for seed,record in zip(d.SEEDS,lines):
        core,digest=d.load_core(seed)
        with np.load(path/f'line{seed}.npz',allow_pickle=False) as stack:
            a={k:stack[k] for k in stack}
        assert str(a['source'])==digest
        assert all(np.isfinite(v).all() for k,v in a.items() if k!='source')
        pair=restore(a,'seq')
        for prefix,stage,n in [('main',11,32),('independent',12,16)]:
            x,cuts,labels=d.worlds(seed,stage,n)
            np.testing.assert_array_equal(x,a[prefix+'_x'])
            np.testing.assert_array_equal(cuts,a[prefix+'_cuts'])
            np.testing.assert_array_equal(d.raw_forecasts(core,x),a[prefix+'_p'])
            for mode,y in labels.items():
                np.testing.assert_array_equal(y,a[mode+'_y'])
        for i,(start,end) in enumerate(a['main_cuts']):
            for mode,t in (('never',start),('lasting',end)):
                np.testing.assert_array_equal(a['switch_choices'][i,:t+1],
                                              a[mode+'_choices'][i,:t+1])
        np.testing.assert_array_equal(a['switch_choices'][...,4],a['never_choices'][...,0])
        np.testing.assert_array_equal(a['switch_choices'][...,3],a['lasting_choices'][...,3])
        line_rows=[v for v in rows if int(v['seed'])==seed]
        records={(v['panel'],v['arm'],v['window']):v for v in line_rows}
        assert len(records)==264
        for mode in d.PANELS:
            one_at_a_time(core,pair,a,mode)
            direct_rules(a,mode)
            recompute(seed,a,mode,records)
        res=d.contrasts(line_rows)
        d.cost_adjustments(res,a['switch_choices'][...,0])
        assert record=={k:str(v) for k,v in res.items()}
        if retrain:
            rr,copy=d.line(seed)
            assert set(a)==set(copy)
            for k,v in a.items():
                np.testing.assert_array_equal(v,copy[k],strict=True)
            assert line_rows==[{k:str(v) for k,v in r.items()} for r in rr]
        print(seed,'verified',flush=True)
    s=json.loads((path/'summary.json').read_text())
    assert d.summary(lines)==s
    print('13 frozen cores, 116480 online decisions checked, paired prefixes, scores and verdict OK')
    if retrain:
        print('Retraining: recorded arrays and scores matched exactly')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('results',type=Path)
    args.add_argument('--retrain',action='store_true')
    if not __debug__:
        raise RuntimeError('Run without -O')
    opt=args.parse_args()
    verify(opt.results,opt.retrain)
