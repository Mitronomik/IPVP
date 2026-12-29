"""Recalculate the round 3 descriptive results directly from recorded arrays.
Independent of training code, weights, simulator and reported summaries.
"""
from pathlib import Path
import json
import sys
import numpy as np


def data(path):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def routing(root):
    blocks=[data(root/f'{seed}_{i:02d}.npz') for seed in (5100001,5200001,5300001)
            for i in (0,4,8)]
    def joined(k):
        return np.concatenate([z[k] for z in blocks])
    pair=joined('kind')==1
    assert pair.shape==(36,4,72) and np.all(pair.sum(-1)==24)
    assert np.unique(joined('seeds')).size==324
    mse,cost,pred,choice=[joined(k)[pair] for k in ('mse','cost','gain','decision')]
    truth=mse[:,0:1]-mse[:,1:]
    chance=truth.max(1)>1.e-10
    fees=np.array([14662,0,12288,12288,12288,14662,14662])
    columns=('V','R','J','S','price_only','ignore_price','shuffled')
    profiles=[]
    for j,tariff in enumerate((0,.003,.012)):
        ids=choice[:,j,:]
        row=np.arange(len(ids))[:,None]
        assert np.array_equal(ids[:,0],np.argmax(pred-tariff*cost/1.e6,axis=1))
        assert np.array_equal(ids[:,4],np.argmin(cost,axis=1))
        assert np.array_equal(ids[:,5],np.argmax(pred,axis=1))
        m=mse[row,ids]
        compute=cost[row,ids]+fees
        total=m+tariff*compute/1.e6
        policy={}
        for i,k in enumerate(columns):
            policy[k]=dict(mse=m[:,i].mean(),operations=compute[:,i].mean(),
                           total=total[:,i].mean(),strict=int(joined('strict')[pair][row,ids][:,i].sum()))
        profiles.append(dict(rate=tariff,policies=policy))
        if j==1:
            raw=m[:,1]-m[:,0]
            expense=tariff*(compute[:,1]-compute[:,0])/1.e6
            delta=(raw+expense).reshape(36,-1).mean(1)
            details=dict(n_pairs=len(m),trajectories=len(delta),opportunities=int(chance.sum()),
                         better=int((raw>1.e-10).sum()),worse=int((raw< -1.e-10).sum()),
                         raw_mse_gain=raw.mean(),cost_saving=expense.mean(),
                         total_gain=delta.mean(),per_series=delta.reshape(3,12).mean(1).tolist(),
                         gain_mse_if_possible=raw[chance].mean(),net_gain_if_possible=(raw+expense)[chance].mean())
    details.update(prediction_mse=((pred[:,1:]-truth)**2).mean(),zero_prediction_mse=(truth**2).mean(),
                   rates=profiles)
    return details


def temporal(root,periods):
    # Index the recorded trajectories without importing simulator functions.
    all_hits=[]
    counts=np.zeros((2,2),dtype=int)
    trials=[]
    for seed in (730291,730303,730319):
        for p in periods:
            d=data(root/f'events_{seed}_{p}.npz')
            trace=d['trace']
            assert trace.shape==(8,4,512,16)
            act=trace%8
            observed=trace//8
            assert act.max()<p
            assert np.array_equal(observed,(d['bits'][None]>>(7-act))&1)
            for left,right in ((0,1),(2,3)):
                different=observed[:,left]!=observed[:,right]
                same=(different.cumsum(-1)-different)==0
                assert not ((act[:,left]!=act[:,right])&same).any()
            for j,start in enumerate(d['onset'].astype(int)):
                t=slice(start,start+6)
                assert np.array_equal(act[:,2,j,:start+2],act[:,3,j,:start+2])
                truth=d['truth'][:,j,t]
                acts=act[:,:,j,t]
                all_hits.append(acts==truth)
                mem=d['memory'][:,j,t]
                long,short=mem%8,mem//8%8
                outside=(acts[0]!=long)&(acts[0]!=short)
                both=(long!=truth)&(short!=truth)
                for i,mask in enumerate((both[:2],~both[:2])):
                    counts[i]+=[outside[:2][mask].sum(),mask.sum()]
                # Only first outside choice within four probes of a real shift.
                positions=np.flatnonzero(outside[1,:4])
                if not positions.size:
                    assert d['at'][j]==-1
                    continue
                pos=start+int(positions[0])
                assert pos==d['at'][j]
                sh=d['shadow'][:,j,:]
                assert sh[0,0]%8==act[0,1,j,pos]
                assert sh[1,0]%8==d['memory'][1,j,pos]//64
                donor=d['donor'][j]
                assert sh[0,0]//8==observed[0,1,donor,d['at'][donor]]
                actual=act[0,1,j,pos+1:pos+3]
                trials.append(np.vstack([actual,sh[:,1:]%8])==d['new'][j])
    hits=np.stack(all_hits)
    arms=['agent','restricted','random_outside','long','recent','next','cycle','random']
    profiles={k:{w:hits[:,i,j,:].mean() for j,w in enumerate(('stable','shift','miss_stable','miss_shift'))}
              for i,k in enumerate(arms)}
    interventions=np.stack(trials).mean(2)
    a,b,c=interventions.mean(0)
    return dict(families=len(hits),profiles=profiles,
                outside_when_both_wrong=counts[0].tolist(),outside_when_either_right=counts[1].tolist(),
                selected=len(trials),subsequent=dict(real=a,permuted=b,forced=c),
                following_gain_permuted=a-b,following_gain_forced=a-c,
                following_extra_hits_per_shift_family=2*(a-c)*len(trials)/len(hits))


def depth(root):
    depths=np.array([1,2,4])
    modes=['full','rare','late','both','none']
    cells={name:[] for name in modes}
    for seed in range(43001,43014):
        d=data(root/f'line{seed}.npz')
        p=d['p'].astype(float)
        y=d['y']
        cuts=d['cuts'].astype(int)
        assert p.shape==(48,128,3) and y.shape==(3,48,128)
        util=.25-(y[0,:,:,None]-p)**2-.01*depths
        def value(idx):
            return np.take_along_axis(util,idx[...,None],-1).mean()
        row=np.arange(48)[:,None]
        def around(x,start,n=24):
            return x[row,start[:,None]+np.arange(n)]
        for i,k in enumerate(modes):
            valid=d['rare'] if k in ('rare','both') else np.full_like(d['rare'],k!='none')
            lag=7 if k in ('both','late') else 1
            q=d['choices'][i]
            main=q[0,:,:,0]
            levels=depths[main]
            net=value(main)
            record=dict(net=net,vs_rule=net-value(q[0,:,:,1]),vs_blind=net-value(d['blind']),
                        vs_fixed=net-util[...,int(d['fixed'])].mean(),
                        before=around(levels,cuts[:,0]-8,8).mean())
            for index,(label,sign) in enumerate((('loss',-1),('restore',1)),1):
                change=(y[0]!=y[index])&valid
                t=cuts[:,index-1]
                earliest=np.where(change,np.arange(128)+lag,999).min(1)
                # Same observations imply same actions for both the learned and threshold rule.
                mask=np.arange(128)<earliest[:,None]
                assert np.array_equal(q[0][mask],q[index][mask])
                for n in (8,24):
                    record[label+'_no_bit_'+str(n)]=(earliest>=t+n).mean()
                z=around(levels,t)
                reference=around(depths[q[index,:,:,0]],t)
                record[label]=z[:,16:24].mean()
                record[label+'_paired']=sign*(z[:,16:24]-reference[:,16:24]).mean()
                record[label+'_curve']=z.mean(0)
            good=record['before']>=1.8 and record['restore']>=1.8 and record['loss']<=1.8
            good=good and min(record['loss_paired'],record['restore_paired'])>=.40
            record['passed']=int(good and min(record['vs_fixed'],record['vs_blind'])>=.003)
            cells[k].append(record)
    result={}
    for k,lines in cells.items():
        stats={}
        for field in lines[0]:
            a=np.array([r[field] for r in lines])
            if field=='passed':
                stats[field]=int(a.sum())
            elif a.ndim==2:
                stats[field]=a.mean(0).tolist()
            else:
                h=2.178813*a.std(ddof=1)/np.sqrt(13)
                stats[field]=[a.mean(),a.mean()-h,a.mean()+h]
        result[k]=stats
    return result


def recalc(roots):
    if not __debug__:
        raise ValueError('Run without -O')
    a,b,c=(Path(p)/'results' for p in roots)
    return dict(routing=routing(a),temporal=temporal(b,[3,4,5]),
                transfer=temporal(b,[7]),depth=depth(c))


if __name__=='__main__':
    print(json.dumps(recalc(sys.argv[1:]),indent=2,allow_nan=False))
