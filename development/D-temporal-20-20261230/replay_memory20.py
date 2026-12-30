"""Forward replay one incident at a time using only saved arrays and NumPy.

Only the physical verifier at the end of a tick uses its hidden cause.
Earlier measurements enter via the prior tick's response on the same history.
"""
from pathlib import Path
import sys
import numpy as np


def check(got,expected):
    np.testing.assert_allclose(got,expected,rtol=3.e-12,atol=5.e-13,equal_nan=False)
    return float(np.max(np.abs(got-expected)))


def norm(x):
    return np.sqrt(np.einsum('...i,...i->...',x,x))


def network(weights,prefix,x):
    def w(letter):
        return weights[prefix+'_'+letter]
    hidden = np.tanh(x @ w('a')+w('b'))
    return hidden @ w('c')+w('e')


def context(alarm,sigma,width,past):
    """No clock, response to the current probe, node label or cost outcome."""
    n = len(alarm)
    sensor = np.column_stack((8*norm(alarm),5*alarm,10*sigma,width/6))
    if past is None:
        previous = np.zeros((n,3,2))
    else:
        previous = np.stack((np.ones_like(past),past),axis=-1)
    return np.concatenate([np.broadcast_to(sensor[:,None,:],(n,3,7)),previous],axis=-1)


def acquire(weights,features,tariff):
    predicted = network(weights,'value',features)/100
    scores = tariff[:,None,:]+np.pad(predicted,[(0,0),(0,0),(1,0)])
    return scores,scores.argmin(-1)


def diagnosis(weights,features,alarm,q,reading,knockout,forget=False):
    x = features.copy()
    if forget:
        x[...,7:] = 0.
    if q!=0:
        a = alarm[:,None]
        response = reading[...,q-1,:]
        proj = np.sum(response*a,axis=-1)/(np.sum(a*a,axis=-1)+.0001)
        extra = np.stack((np.clip(proj,-4.,4.),8*norm(response)),axis=-1)
        x = np.concatenate((x,extra),axis=-1)
    if q==1:
        mags = norm(knockout)
        x = np.concatenate((x,8*np.stack((mags.max(-1),mags.sum(-1)),axis=-1)),axis=-1)
    prefix = ('nohistory' if forget else 'full')+str(q)
    logits = network(weights,prefix,x)
    raw = np.exp(logits-logits.max(axis=-1,keepdims=True))
    return raw/raw.sum(axis=-1,keepdims=True)


def delayed(z,drift,noise,label,alarm):
    """Physical reversal on the initial unit axis, before delayed sensor noise."""
    p,v,u = z[:,:2],z[:,2:4],z[:,4:]
    np.testing.assert_array_equal(norm(u),1.)
    # For -u, an actuator deviation projects with sign -1. World drift keeps +1.
    scale = np.array([0.,-1.,1.])[label]
    neutral = .55*p+.71*(.58*v-.55*u)
    effect = np.tanh(neutral[:,None]+scale[...,None]*drift[:,None])-np.tanh(neutral[:,None])
    result = effect+noise[:,None]
    proj = (result*alarm[:,None]).sum(-1)/((alarm**2).sum(-1)[:,None]+.0004)
    return result,np.clip(proj,-3.,3.)


def verify_panel(root,weights,key):
    with np.load(root/(key+'.npz'),allow_pickle=False) as file:
        d = {k:file[k] for k in ('modes','alarm','sigma','width','tariff','scores','route','reading',
                                'effect','qprob','forget','prob','node','qnode','cause','delayed','action')}
    with np.load(root/(key+'-raw.npz'),allow_pickle=False) as raw:
        initial,drift,noise = raw['initial'],raw['drift'],raw['audit_noise']
    old = None
    worst = 0.
    for t in range(4):
        alarm = d['alarm'][:,t]
        x = context(alarm,d['sigma'][:,t],d['width'],old)
        score,selection = acquire(weights,x,d['tariff'][:,t])
        worst = max(worst,check(score,d['scores'][:,:,t]))
        route = d['route'][:,:,t,list(d['modes']).index('full')]
        np.testing.assert_array_equal(selection,route)
        reading = d['reading'][:,:,t]
        effects = d['effect'][:,:,t]
        for mode,bank in [('full','qprob'),('nohistory','forget')]:
            k = list(d['modes']).index(mode)
            candidate = np.stack([diagnosis(weights,x,alarm,q,reading,effects,mode=='nohistory')
                                  for q in range(4)],axis=2)
            worst = max(worst,check(candidate,d[bank][:,:,t]))
            if t==0 or mode=='nohistory':
                # Blind q0 without history sees the exact same signal in all three worlds.
                check(candidate[:,:,0],np.repeat(candidate[:,:1,0],3,axis=1))
                blind = candidate[:,:,0].argmax(-1)
                np.testing.assert_array_equal(blind,np.repeat(blind[:,:1],3,axis=1))
            i,j = np.indices(selection.shape)
            chosen = candidate[i,j,selection]
            worst = max(worst,check(chosen,d['prob'][:,:,t,k]))
            node = d['qnode'][:,:,t][i,j,selection]
            np.testing.assert_array_equal(node,d['node'][:,:,t,k])
            guess = chosen.argmax(-1)
            action = np.where(chosen.max(-1)>=.6,np.where(guess==0,node+1,guess+6),0)
            np.testing.assert_array_equal(action,d['action'][:,:,t,k])
        # Do not let this event's response influence its own decision.
        measured,old = delayed(initial[:,t],drift[:,t],noise[:,t],d['cause'][:,:,t],alarm)
        worst = max(worst,check(measured,d['delayed'][:,:,t]))
    print(key,'1536 routes and delayed observations, 12288 Full/NoHistory posteriors,',
          '3072 action choices. Max absolute discrepancy',worst)


def verify(root):
    with np.load(root/'models.npz',allow_pickle=False) as data:
        weights = {k:data[k] for k in data.files}
    for key in ('test','confirm'):
        verify_panel(root,weights,key)


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B replay_memory20.py LIFE_RESULTS')
    verify(Path(sys.argv[1]))
