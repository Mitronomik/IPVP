"""Descriptive cross-checks from saved action arrays. No fitted models or experiment code."""
from pathlib import Path
import json
import sys
import numpy as np


def data(path):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def interval(v):
    # Independent units are trained systems, not their individual observations.
    assert len(v)==13
    m=v.mean()
    h=2.178813*v.std(ddof=1)/np.sqrt(13)
    return [m,m-h,m+h]


def routing(folder):
    blocks=[data(folder/f'{seed}_{offset:02d}.npz') for seed in (4100001,4200001,4300001)
            for offset in (0,4,8)]
    def joined(name):
        return np.concatenate([b[name] for b in blocks])
    requests=joined('pool_request')
    assert requests.shape==(36,4,2,30) and np.all(np.diff(requests,axis=-1)>0)
    assert requests.min()>=0 and requests.max()<120
    counts=(np.ptp(joined('pool_feedback'),axis=-1)>1.e-10).sum((0,1,3))
    pairs=joined('kind')==1
    assert (pairs.sum((1,2))==72).all()
    def panel(name):
        return joined(name)[pairs].reshape(36,72,3)
    err=panel('mse')
    choice=panel('choice')
    strict=panel('strict')
    modes={'active':choice[:,:,0],'uniform':choice[:,:,2],'fixed_R':np.zeros((36,72),int)}
    losses={}
    hits={}
    for name,which in modes.items():
        key=(np.arange(36)[:,None],np.arange(72),which)
        losses[name]=err[key]
        hits[name]=int(strict[key].sum())
    a=losses['active']
    r=losses['fixed_R']
    diagnostics={}
    for k in ('uniform','fixed_R'):
        delta=(losses[k]-a).mean(1)
        leave=(delta.sum()-delta)/35
        diagnostics[k]=dict(mean_gain=delta.mean(),leave_one_out=[leave.min(),leave.max()],
                            winning_trajectories=int((delta>1e-10).sum()),
                            losing_trajectories=int((delta< -1e-10).sum()))
    result=dict(requested_per_arm=requests.size//2,informative_A_U=counts.tolist(),
                n_pairs=a.size,strict=hits,mse={k:v.mean() for k,v in losses.items()},
                possible_improvements=int((r-err.min(2)>1e-10).sum()),
                improved=int((r-a>1e-10).sum()),worsened=int((a-r>1e-10).sum()),
                gains_against_controls=diagnostics)
    report=json.loads((folder/'summary.json').read_text())
    for name,key in zip(modes,('A','U','R')):
        assert report['policies'][key]['strict']==hits[name]
        assert abs(report['policies'][key]['mse']['pair']-result['mse'][name])<1e-12
    assert report['training']['informative_A_U']==counts.tolist()
    return result


def temporal(folder,periods):
    spans=[]
    for seed in (620291,620303,620311):
        for p in periods:
            d=data(folder/f'events_{seed}_{p}.npz')
            trace=d['trace']
            assert trace.shape==(7,4,512,16)
            act=trace%8
            observed=trace//8
            assert act.max()<p
            assert np.array_equal(observed,(d['bits'][None]>>(7-act))&1)
            # Equal inputs must yield equal decisions through the first different observation.
            for left,right in [(0,1),(2,3)]:
                different=(observed[:,left]!=observed[:,right])
                same_before=(different.cumsum(-1)-different)==0
                assert not ((act[:,left]!=act[:,right])&same_before).any()
            for j,start in enumerate(d['onset'].astype(int)):
                t=slice(start,start+6)
                assert np.array_equal(act[:,2,j,:start+2],act[:,3,j,:start+2])
                assert (observed[:,2:,j,start]==0).all()
                options=d['proposals'][:,j,t]
                block=np.concatenate([act[:,:,j,t],d['truth'][None,:,j,t],
                                      (options%8)[None],(options//8)[None]])
                spans.append(block)
    x=np.stack(spans,axis=2)
    hit=x[:7]==x[7]
    l,r=x[8],x[9]
    assert ((x[0]==l)|(x[0]==r)).all()
    prefer=(x[0]==r)&(r!=l)
    def rate(test):
        return [int(prefer[:2][test[:2]].sum()),int(test[:2].sum())]
    metrics={}
    for i,name in enumerate(('agent','long','recent','two','coin','next','random')):
        metrics[name]=dict(stable=hit[i,0].mean(),shift=hit[i,1].mean(),
                           shift_by_step=hit[i,1].mean(0).tolist())
    # For the stable twin use the new position of its shifted counterpart as a decoy.
    new=x[7,3,:,2:]
    gain=(x[0,3,:,2:]==new).mean()-(x[0,2,:,2:]==new).mean()
    return dict(paired_families=len(spans),policies=metrics,paired_gain=gain,
                paired_cost=hit[1,2,:,2:].mean()-hit[0,2,:,2:].mean(),
                choose_recent_when_only_recent_correct=rate((r==x[7])&(l!=x[7])),
                choose_recent_when_only_long_correct=rate((l==x[7])&(r!=x[7])))


def depth(folder):
    k=np.array([1,2,4])
    lines=[]
    profiles=[]
    for seed in range(42001,42014):
        d=data(folder/f'line{seed}.npz')
        cuts=d['main_cuts'].astype(int)
        assert cuts.shape==(32,2)
        y=d['switch_y']
        ids=d['switch_choices']
        for twin in ('never','lasting'):
            diff=d[twin+'_y']!=y
            common=(diff.cumsum(1)-diff)==0
            assert np.array_equal(ids[common],d[twin+'_choices'][common])
            assert np.array_equal(ids[...,3],d[twin+'_choices'][...,3])
        p=d['main_p'].astype(float)
        utility=.25-(p-y[...,None])**2-.01*k
        u=np.take_along_axis(utility,ids,axis=-1)
        v=u.mean((0,1))
        value={f'vs_{name}':v[0]-v[i] for i,name in enumerate(
            ('seq','once','masked','historyless','sham','rule','fixed','one','two','four')) if i}
        a,b=cuts.T
        def curve(start,panel):
            pos=start[:,None]+np.arange(16)
            return k[d[panel+'_choices'][np.arange(32)[:,None],pos,0]].mean(0)
        profiles.append([curve(a,'switch'),curve(a,'never'),curve(b,'switch'),curve(b,'lasting')])
        def step_values(values,t):
            return values[np.arange(len(t))[:,None],t[:,None]+np.arange(8)]
        def avg(t,panel='switch'):
            return step_values(k[d[panel+'_choices'][...,0]],t).mean()
        value.update(before=avg(a-8),down=avg(a+8),restored=avg(b+8),
                     early_down=avg(a),early_back=avg(b),
                     reduce=avg(a+8,'never')-avg(a+8),resume=avg(b+8)-avg(b+8,'lasting'),
                     loss_vs4=step_values(u[...,0]-u[...,9],a+8).mean(),
                     back_vs1=step_values(u[...,0]-u[...,7],b+8).mean(),
                     charged_vs_once=v[0]-v[1]-.01*(240/288)*(ids[...,0]>0).mean())
        lines.append(value)
    stats={key:interval(np.array([line[key] for line in lines])) for key in lines[0]}
    report=json.loads((folder/'summary.json').read_text())
    for key in stats:
        if key in report['estimates']:
            np.testing.assert_allclose(stats[key],report['estimates'][key],atol=1e-10,rtol=0)
    counts=[]
    for line in lines:
        good=all(line[key]>=limit for key,limit in dict(before=2,restored=2,reduce=.75,resume=.75,
                 loss_vs4=.03,back_vs1=.03,vs_historyless=.005,vs_fixed=.005).items())
        counts.append(bool(good and line['down']<=1.75))
    assert sum(counts)==report['passing']
    profile=dict(zip(('loss','never','return','lasting'),np.mean(profiles,axis=0).tolist()))
    return dict(passing=sum(counts),paired_episodes=32*len(lines),estimates=stats,profile=profile)


def recalc(roots):
    if not __debug__:
        raise ValueError('Run without -O')
    a,b,c=(Path(p)/'results' for p in roots)
    return dict(routing=routing(a),temporal=temporal(b,[3,4,5]),transfer=temporal(b,[7]),depth=depth(c))


if __name__=='__main__':
    print(json.dumps(recalc(sys.argv[1:]),indent=2,allow_nan=False))
