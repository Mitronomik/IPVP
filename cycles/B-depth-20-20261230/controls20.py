"""Independent D0 knockout replay, direction baseline and stronger q2 comparator."""
import argparse
import json
from pathlib import Path
import numpy as np


def unpack(start,n):
    a,b,c,d,e,tail = np.split(start,np.cumsum([4*n,n*n,2*n,n,2]))
    assert not np.any(tail) and len(start)==230
    return a.reshape(n,4),b.reshape(n,n),c.reshape(2,n),d,e


def signal(weights,x,scale):
    """Mean output of a D0 copy at zero initial state with specified last-node gains."""
    a,b,c,d,e = weights
    h0 = np.zeros((len(x),len(d)))
    h = np.tanh(x @ a.T+h0 @ b.T+d)
    return ((h*scale) @ c.T+e).mean(axis=0)


def effects(weights,diag,scale):
    on = signal(weights,diag,scale)
    row = []
    for j in range(len(scale)):
        off = scale.copy()
        off[j] = 0.
        row.append(on-signal(weights,diag,off))
    return np.array(row)


def residuals(r,cols):
    a,b = r
    denom = np.linalg.norm(cols,axis=1)*np.linalg.norm(r)
    return np.divide(abs(a*cols[:,1]-b*cols[:,0]),denom,
                     out=np.ones_like(denom,dtype=float),where=denom>0)


def replace(action,address):
    """Change only the localization, holding all decisions to intervene fixed."""
    alt = np.broadcast_to(address,action.shape)
    return np.where((action>0)&(action<=6),1+alt,action)


def loss_for(loss,action,price):
    measured = np.take_along_axis(loss,action[...,None],axis=-1)[...,0]
    return measured+(action!=0)*.00025+price


def directions(d,raw):
    columns = np.full((128,4,6),2.)
    contrib = columns.copy()
    replay = np.zeros((128,3,4,6,2))
    changes = 0
    for i in range(128):
        n = int(d['width'][i])
        w = unpack(raw['start'][i],n)
        for t in range(4):
            j = d['target'][i,t]
            weak = raw['loss_gain'][i,t]
            assert 0<weak<=1 and 0<=j<n
            obs = raw['diag'][i,t]
            assert obs.shape==(4,4)
            r = d['alarm'][i,t]
            healthy = d['contrib'][i,t,:n]
            np.testing.assert_allclose(r,healthy[j]*weak,atol=1.e-10,rtol=0.)
            columns[i,t,:n] = residuals(r,w[2].T)
            contrib[i,t,:n] = residuals(r,healthy)
            nominal = effects(w,obs,np.ones(n))
            for z in range(3):
                scale = np.ones(n)
                if d['cause'][i,z,t]==0:
                    scale[j] = 1.-weak
                measured = effects(w,obs,scale)
                replay[i,z,t,:n] = measured-nominal+raw['noise'][i,t,:n]
                changes += n
    np.testing.assert_allclose(replay,d['effect'],atol=1.e-10,rtol=0.)
    return columns,contrib,replay,dict(node_probes=changes,
                       max_error=float(abs(replay-d['effect']).max()))


def margin(z,target,width):
    address = z.argmin(-1)
    ordered = np.sort(z,axis=-1)
    true = np.take_along_axis(z,target[...,None],axis=-1)[...,0]
    r = {}
    for key,sel in [('all',width>0),('width3',width==3),('width6',width==6)]:
        dif = (ordered[...,1]-ordered[...,0])[sel]
        r[key] = dict(targets=int(dif.size),correct=int((address[sel]==target[sel]).sum()),
                      ties=int((dif==0).sum()),min_margin=float(dif.min()),
                      worst_true_residual=float(true[sel].max()))
    return r


def one(root,out,part):
    with np.load(root/(part+'.npz'),allow_pickle=False) as archive:
        d = {k:archive[k] for k in ('seeds','width','cause','target','alarm','tariff','effect',
                   'contrib','daction','loss','modes','action','route','rule')}
    with np.load(root/(part+'-raw.npz'),allow_pickle=False) as archive:
        raw = {k:archive[k] for k in ('start','diag','loss_gain','noise')}
    a,b,replay,status = directions(d,raw)
    index = np.argmin(b,axis=-1)
    mask = np.arange(6)<d['width'][:,None,None,None]
    norm = np.where(mask,np.linalg.norm(d['effect'],axis=-1),-np.inf).argmax(-1)
    chosen = d['daction']
    prices = d['tariff']
    actions,amounts,impacts,events = {},{},{},{}
    for k,j in enumerate(('full','nomap','shuffle')):
        choices = chosen[...,k]
        actions[j] = choices
        for cond,name in [(a.argmin(-1)[:,None,:],'angle_C'),(index[:,None,:],'angle_contrib'),
                          (norm,'norm')]:
            actions[j+'_'+name] = replace(choices,cond)
    for k in actions:
        amounts[k] = prices[:,None,:,1]
    actions['q2'] = d['rule']
    actions['q2_angle'] = replace(d['rule'],index[:,None,:])
    assert np.isin(actions['q2'],np.arange(9)).all()
    assert np.all((actions['q2']>6)|(actions['q2']<=d['width'][:,None,None]))
    amounts['q2'] = amounts['q2_angle'] = prices[:,None,:,2]
    full = d['modes'].tolist().index('full')
    actions['policy'] = d['action'][...,full]
    amounts['policy'] = np.take_along_axis(prices[:,None,:,:],
                         d['route'][...,full,None],axis=-1)[...,0]
    self = d['cause']==0
    for k,action in actions.items():
        total = loss_for(d['loss'],action,amounts[k])
        impacts[k] = total
        correct = (action==d['target'][:,None,:]+1)&self
        fail = d['loss'][...,0]+amounts[k]
        stats = dict(correct=int(correct.sum()),not_better_than_decline=int((correct&(total>=fail)).sum()))
        for group,sel in [('all',np.ones_like(self)),('self',self),('other',~self),
                          ('motor',d['cause']==1),('world',d['cause']==2)]:
            stats[group] = dict(n=int(sel.sum()),J=float(total[sel].mean()))
        events[k] = stats
    change = actions['q2']!=actions['q2_angle']
    np.savez_compressed(out/(part+'.npz'),replay=replay,seeds=d['seeds'],width=d['width'],
           target=d['target'],cause=d['cause'],angle_C=a,angle_contrib=b,norm=norm,
           modes=np.array(list(actions)),action=np.stack(list(actions.values()),-1),
           J=np.stack(list(impacts.values()),-1))
    print(part,status['node_probes'],'unit effects verified, max abs error',status['max_error'])
    return dict(replay=status,from_C=margin(a,d['target'],d['width']),
          from_contrib=margin(b,d['target'],d['width']),q2_changed=int(change.sum()),
          q2_changed_self=int((change&self).sum()),events=events)


def main(root,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    out.mkdir(exist_ok=False)
    report = {name:one(root,out,name) for name in ('test','confirm')}
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('life_results',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    main(args.life_results,args.output)
