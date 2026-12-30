"""Cross-check the primary studies, then independently verify H21-P."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_1samp
from followup import summarize,MODES

ROOT = Path(__file__).resolve().parent
eq = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=1.e-10,atol=2.e-14)


def read(path):
    return json.loads(path.read_text())


def transfer(d,s,weights):
    eq(d['modes'],MODES)
    q,active = d['route'],d['action']
    assert q.shape==active.shape==(128,3,48,5)
    assert np.isin(q,range(5)).all()
    prior = np.zeros_like(active)
    prior[:,:,1:] = active[:,:,:-1]
    proposal = np.take_along_axis(d['proposal'],q,axis=-1)
    eq(active,np.where(proposal<0,prior,proposal))
    bill = np.take_along_axis(d['loss'][:,None],active,axis=-1)+.0006*(q>=2)+.00025*(active!=prior)
    close(bill,d['J'])
    total = (q>=2).cumsum(2)
    assert (total<=16).all()
    assert (total[...,3]<=1+np.arange(48)//3).all()
    eq(q[...,4]>=2,np.broadcast_to(np.arange(48)%3==0,q.shape[:-1]))
    # Reconstruct the controller without calling Life, from prior actions,
    # chosen measurements and realised losses only.
    state = np.zeros((128,3,5,6))
    for t in range(48):
        before = prior[:,:,t,:]
        label = np.where(before==0,-1,np.where(before>6,before-6,0))
        cue = np.broadcast_to(d['cue'][:,:,t,None],label.shape)
        sig = d['alarm'][:,t]
        x = np.c_[5*sig,8*np.linalg.norm(sig,axis=-1),10*d['sigma'][:,t],d['width']/6.]
        z = state.copy()
        z[:,:,1,[0,2,3,5]] = 0
        z[:,:,2] = 0
        features = np.concatenate((np.broadcast_to(x[:,None,None],(*before.shape,7)),
                     label[...,None]==np.arange(3),cue[...,None]==np.arange(3),
                     (label==cue)[...,None],(before==1+d['loc'][:,None,t,None])[...,None],z),axis=-1)
        net = np.tanh(features@weights['final_a']+weights['final_b'])
        costs = np.zeros((*before.shape,5))
        costs[...,1:] = (net@weights['final_c']+weights['final_e'])/100
        if not t:
            costs[...,1] = np.inf
        spent = total[:,:,t-1] if t else np.zeros_like(before)
        affordable = spent<np.array([16,16,16,1+t//3,16])
        costs[...,2:] = np.where(affordable[...,None],costs[...,2:],np.inf)
        if t%3:
            costs[:,:,4,2:] = np.inf
        else:
            costs[:,:,4,:2] = np.inf
        routes = q[:,:,t]
        eq(routes,costs.argmin(-1))
        obs = np.take_along_axis(d['diag'][:,None,t],np.maximum(0,routes-2),axis=-1)
        err = np.take_along_axis(d['loss'][:,None,t],active[:,:,t],axis=-1)
        value = (10*err).clip(0,3)
        stable = np.where(cue==d['cue'][:,:,t-1,None],1.,-1.) if t>1 else np.zeros_like(cue)
        state[...,0] = np.where((routes>=2)&(cue>=0),
                                .45*state[...,0]+.55*np.where(obs==cue,1.,-1.),.94*state[...,0])
        state[...,1] = .65*state[...,1]+.35*stable
        state[...,3] = value-state[...,2]
        state[...,2] = .85*state[...,2]+.15*value
        state[...,4] = stable
        state[...,5] = routes>=2
    assert s==summarize(d)
    mean = bill.mean((1,2))
    changes = (q==1)&(prior!=active)
    def contrast(x,phase):
        rows = []
        for i,b in enumerate(d['bounds'][:,phase]):
            z = x[i,:,b+6:b+12].mean(1)
            rows.append(z[0 if phase else 2]-z[1])
        return np.array(rows)
    low,high = [contrast(q==1,i) for i in range(2)]
    diff = dict(paced_full=mean[:,0]-mean[:,3],paced_clock=mean[:,4]-mean[:,3],
                outcome=mean[:,1]-mean[:,0],traces=mean[:,2]-mean[:,0],
                response_drop=low[:,0]-low[:,1],response_return=high[:,0]-high[:,1],
                actual_return=contrast(changes,1)[:,0])
    tests = s['tests']
    previous = 0
    for j,key in enumerate(sorted(diff,key=lambda k:ttest_1samp(diff[k],0).pvalue)):
        x = diff[key]
        stat = ttest_1samp(x,0.)
        ci = stat.confidence_interval()
        previous = min(1.,max(previous,(7-j)*stat.pvalue))
        close([tests[key][a] for a in ('mean','low','high','p','holm')],
              [x.mean(),ci.low,ci.high,stat.pvalue,previous])
        passes = ci.low>0 and previous<=.05 and sum(v.mean()>0 for v in np.split(x,4))>=3
        eq(passes,tests[key]['passed'])


def collect(roots):
    src = [read(p/'results/summary.json') for p in roots]
    studies = {a['id']:s['passed'] for a,s in zip(read(ROOT/'studies.json'),src,strict=True)}
    extra = read(ROOT/'transfer/summary.json')
    cohorts = {}
    paths = read(roots[3]/'paths.json')
    with np.load(roots[0]/'results/models.npz') as data:
        weights = dict(data)
    for name in ('test','confirm'):
        life,route,time,depth = [s[name] for s in src]
        with np.load(roots[0]/'results'/(name+'.npz')) as file:
            d = dict(file)
        with np.load(ROOT/'transfer'/(name+'.npz')) as file:
            paired = dict(file)
        assert not set(d['seeds'][:,0])&set(paired['seeds'][:,0])
        transfer(paired,extra[name],weights)
        paid = d['route'][...,0]>=2
        close(life['J']['full'],route['policy']['full']['J'])
        assert paid.sum()==route['policy']['full']['probes']==sum(life['counts'][2:])
        eq(life['changes'],route['policy']['full']['updates'])
        close(d['J'].mean((0,1,2)),[life['J'][k] for k in d['modes']])
        memory = {}
        for j,key in enumerate(('reduce','reuse')):
            x = np.arange(6,12)+d['bounds'][:,j,None]
            read_count = (d['route'][...,0]==1)
            i = np.arange(128)[:,None]
            delta = read_count[i,0 if j else 2,x].mean()-read_count[i,1,x].mean()
            close(delta,time['main'][key]['mean'])
            memory[key] = time['main'][key]
        growth = paths[name]['counts']
        grow = sum(t['picked'] for t in growth.values())
        assert grow==sum(depth['counts']['full'][3:])
        cohorts[name] = dict(primary=[s[name]['primary'] for s in src],
              practical=[s[name]['practical'] for s in src],cases=paid.size,paid=int(paid.sum()),
              first_half=int(paid[:,:,:24].sum()),J=life['J'],forecast=life['forecast'],
              constant=life['constant'],changes=life['changes'],helped=life['helped'],hurt=life['hurt'],
              memory=memory,growth=grow,helpful_growth=sum(t['picked_improved'] for t in growth.values()),
              depth_J=depth['J'])
    return dict(passed=all(studies.values()),studies=studies,cohorts=cohorts,transfer=extra)


if __name__=='__main__':
    if len(sys.argv)!=5 or not __debug__:
        raise SystemExit('python3 -B collect.py LIFE ROUTING TEMPORAL DEPTH')
    print(json.dumps(collect(list(map(Path,sys.argv[1:]))),indent=2,allow_nan=False))
