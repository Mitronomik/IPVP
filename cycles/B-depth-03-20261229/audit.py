"""Read-only replay of packet delivery, decisions, utilities and paired contrasts."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import torch
import depth3 as d


def restore(z,prefix):
    net=d.mlp()
    net.load_state_dict({k:torch.tensor(z[prefix+'_'+k]) for k in net.state_dict()})
    return net.eval().requires_grad_(False)


def replay(z):
    """No y[:,t] or later packet can enter the state at t."""
    x,y,rare,p=z['x'],z['y'],z['rare'],z['p']
    n,T=rare.shape
    net=restore(z,'net')
    blind=restore(z,'blind')
    core,digest=d.load_core(int(z['core_seed']))
    assert str(z['core_sha'])==digest
    x2,m2,y2,c2=d.draw(int(z['seed']),11,n)
    for a,b in zip((x,rare,y,z['cuts']),(x2,m2,y2,c2)):
        np.testing.assert_array_equal(a,b,strict=True)
    np.testing.assert_array_equal(p,d.forecasts(core,x))
    acts=z['choices']
    seen=np.zeros((5,3,n,T),bool)
    known=np.zeros_like(seen,dtype=float)
    same=np.ones((5,2,n,T),bool)
    actual=np.empty_like(acts[...,0],dtype=np.float32)
    for t in range(T):
        # Receive at most one delayed packet in a channel. Keep the forecast timestamp.
        h=np.zeros((5,3,n,6),dtype='float32')
        for ch,lag in enumerate((1,1,7,7,1)):
            i=t-lag
            if i>=0 and ch!=4:
                arrived=rare[:,i] if ch in (1,3) else np.ones(n,bool)
                seen[ch,:,arrived,t]=True
                rows=np.flatnonzero(arrived)
                if len(rows):
                    first=p[rows,i,0].astype(float)
                    received=y[:,rows,i]
                    known[ch,:,:,t][:,rows]=.25-(first-received)**2
                    same[ch,:,:,t][:,rows]=received[0]==received[1:]
            for off,window in ((0,8),(3,24)):
                lo=max(0,t-window+1)
                ok=seen[ch,:,:,lo:t+1]
                count=ok.sum(-1)
                h[ch,:,:,off]=count/window
                h[ch,:,:,off+1]=known[ch,:,:,lo:t+1].sum(-1)/np.maximum(count,1)
                ages=t-np.arange(lo,t+1)+lag
                h[ch,:,:,off+2]=(ok*ages).sum(-1)/np.maximum(count,1)/32
        # The controller sees only stage one. Stop there if assigned one pass.
        base=np.column_stack([np.abs(x[:,t,:8].astype('float32'))/7,2*abs(p[:,t,0]-.5)])
        base=np.broadcast_to(base,(5,3,n,9))
        f=torch.Tensor(np.concatenate((base,h),-1))
        def pick(m,f):
            a=m(f).numpy()
            return np.argmax(np.concatenate((np.zeros_like(a[...,:1]),a),-1),-1)
        assignment=pick(net,f)
        np.testing.assert_array_equal(assignment,acts[:,:,:,t,0])
        f[...,9:]=0
        np.testing.assert_array_equal(pick(blind,f[0,0]),z['blind'][:,t])
        for ch,(idx,cut,lo,hi) in enumerate(z['rule']):
            confident=np.abs(p[:,t,0].astype(float)-.5)
            rule=np.where(h[ch,:,:,int(idx)].astype(float)<cut,0,
                          np.where(confident>hi,0,np.where(confident>lo,1,2)))
            np.testing.assert_array_equal(rule,acts[ch,:,:,t,1])
        inp=torch.tensor(np.broadcast_to(x[:,t],(5,3,n,11)).reshape(-1,11),dtype=torch.float32)
        state=core.advance(inp,core.start(inp))
        steps=np.array([1,2,4])[assignment].ravel()
        for level in (2,3,4):
            keep=steps>=level
            if keep.any():
                state[keep]=core.advance(inp[keep],state[keep])
        actual[...,t]=core.read(state).numpy().reshape(5,3,n)
    np.testing.assert_allclose(actual,p[np.arange(n)[:,None],np.arange(T),acts[...,0]],rtol=0,atol=2e-6)
    same=np.logical_and.accumulate(same,axis=-1)
    for w in range(2):
        test=same[:,w]
        np.testing.assert_array_equal(acts[:,0][test],acts[:,w+1][test])
    return same


def check_metrics(z,same,ch,ref):
    idx=z['choices'][ch]
    k=np.array([1,2,4])
    a,b=z['cuts'].T
    def mask(start,size=8):
        col=np.arange(128)-start[:,None]
        return (col>=0)&(col<size)
    i,j=np.indices((len(a),128))
    def utility(arm):
        return .25-(z['p'][i,j,arm].astype(float)-z['y'][0])**2-.01*k[arm]
    net=idx[0,:,:,0]
    depth=k[net]
    reward=utility(net)
    row={'net':reward.mean(),'depth':depth.mean(),'rule_depth':k[idx[0,:,:,1]].mean(),
         'before':depth[mask(a-8)].mean(),'down':depth[mask(a+16)].mean(),'back':depth[mask(b+16)].mean()}
    for name,q in [('rule',idx[0,:,:,1]),('blind',z['blind']),('best',int(z['fixed'])),
                   ('one',0),('two',1),('four',2)]:
        row['vs_'+name]=(reward-utility(q)).mean()
    row['charged_vs_rule']=row['vs_rule']-.01*272/288
    for tag,onset,w,sign in [('loss',a,1,-1),('restore',b,2,1)]:
        alt=k[idx[w,:,:,0]]
        for off in (0,8,16):
            s=mask(onset+off)
            row[f'{tag}_{off+1}']=depth[s].mean()
            row[f'{tag}_{off+1}_pair']=sign*(depth-alt)[s].mean()
        for step in (8,24):
            s=mask(onset+step-1,1)
            row[f'{tag}_unseen{step}']=same[ch,w-1][s].mean()
            row[f'{tag}_same{step}']=(depth==alt)[s].mean()
    row['passed']=int(min(row['before'],row['back'])>=1.8 and row['down']<=1.8 and
                      min(row['loss_17_pair'],row['restore_17_pair'])>=.4 and
                      min(row['vs_blind'],row['vs_best'])>=.003)
    assert set(row)==set(ref)-{'seed','channel'}
    for key,v in row.items():
        assert abs(float(ref[key])-v)<1e-12,(key,ref[key],v)


def main(folder):
    assert __debug__
    d.prev.setup()
    with (folder/'lines.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==65
    decisions=arrays=0
    for seed in range(43001,43014):
        with np.load(folder/f'line{seed}.npz',allow_pickle=False) as t:
            z=dict(t)
        assert int(z['seed'])==seed and int(z['core_seed'])==seed-2000
        same=replay(z)
        for ch,name in enumerate(d.CHANNELS):
            ref=next(r for r in rows if int(r['seed'])==seed and r['channel']==name)
            check_metrics(z,same,ch,ref)
        decisions+=z['choices'][...,0].size
        arrays+=len(z)
        print(seed,'online replay passed',flush=True)
    report=json.loads((folder/'summary.json').read_text())
    for name,record in report['channels'].items():
        sub=[r for r in rows if r['channel']==name]
        n=sum(int(r['passed']) for r in sub)
        assert n==record['passing']
        for field,v in record['estimates'].items():
            data=np.array([float(r[field]) for r in sub])
            err=2.178813*data.std(ddof=1)/np.sqrt(13)
            np.testing.assert_allclose([data.mean(),data.mean()-err,data.mean()+err],v,atol=1e-12)
        valid=n>=10 and min(record['estimates'][f][1] for f in ('loss_17_pair','restore_17_pair','vs_blind','vs_best'))>0
        assert record['meets_criteria']==bool(valid)
    assert report['primary']==report['channels']['both']['meets_criteria']
    assert report['beats_rule']==(report['primary'] and report['channels']['both']['estimates']['charged_vs_rule'][1]>0)
    print(decisions,'network decisions,',arrays,'arrays present, 65 rows verified')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    main(parser.parse_args().folder)
