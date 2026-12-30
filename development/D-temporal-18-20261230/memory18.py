"""Reconstruct address interventions from frozen Life-H18 weights and signals."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.special import expit, softmax

EQ = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,atol=2e-12,rtol=2e-12,equal_nan=False)


def memory(events,mode):
    """Return original row indices and an independently assembled event matrix."""
    assert events.ndim==2 and events.shape[1]==16 and len(events)<=3
    which = list(range(len(events)))
    if mode=='blank':
        which = []
    elif mode=='recent':
        which = which[-1:]
    bank = events[which].copy()
    if mode=='shuffle':
        for k in which:
            bank[k,11:] = events[k-1,11:]
    elif mode=='mask':
        k = max(i for i in which if events[i,9]==1)
        bank[k,11:] = 0.
    return which,bank


def forward(w,x,events,mode):
    slots,bank = memory(events,mode)
    keys = np.tanh(bank@w['k'])
    values = np.tanh(bank@w['v'])*expit(bank@w['g'])
    att = np.zeros((2,4))
    features = [x]
    for i,query in enumerate(np.split(x@w['q'],2)):
        prob = softmax(np.r_[keys@query*.5,0.])
        att[i,slots+[3]] = prob
        features.append(prob[:-1]@values)
    a = np.tanh(np.concatenate(features)@w['a']+w['b'])
    return (a@w['c']+w['d'])/100,att


def terminal(weights,x,trial):
    diff = trial[1:3]-trial[3:]
    vec = np.r_[x,trial*10,diff*100]
    hidden = np.tanh(vec@weights['a']+weights['b'])
    return (hidden@weights['c']+weights['d'])/100


def recompute_events(log,signals):
    x = signals['context']
    f = signals['feedback']
    trial = signals['trial']
    pre = .8*log[...,7]+.2*log[...,8]
    curr = .8*f[...,0]+.2*f[...,1]
    progress = pre-curr[...,-1]
    reward = pre-(curr+f[...,2]*5e-10).mean(-1)
    close(signals['reward'],reward)
    close(log[...,7:10],x[...,[1,2,5]]/10)
    close(x[...,1:,5],10*progress[...,:-1])
    EQ(x[...,0,5],0.)
    EQ(trial[log[...,0]!=2],0.)
    route = np.eye(3)[log[...,0].astype(int)]
    effects = np.stack([reward*10,progress*10,100*(trial[...,1]-trial[...,3]),
                        100*(trial[...,2]-trial[...,4]),np.ones_like(reward)],axis=-1)
    features = np.concatenate((x,route,log[...,1:2],effects),axis=-1)
    close(signals['event'],features)


def inspect(data,sig,w,post):
    labels = ['full','blank','shuffle','recent']
    log = data['log']
    names = data['modes'].tolist()
    recompute_events(log,sig)
    stats = {name:dict(choices=0,probes=0) for name in labels}
    checked = dict(choices=0,changed=0,enter_trial=0,terminal_recalculated=0)
    weights = []
    for name in labels:
        j = names.index(name)
        for i in range(len(log)):
            events = sig['event'][i,j]
            for t,row in enumerate(log[i,j]):
                x = sig['context'][i,j,t]
                scores,att = forward(w,x,events[:t],name)
                close(scores,data['scores'][i,j,t])
                close(att,sig['attention'][i,j,t])
                route = int(scores.argmax()) if row[2]<9 else 0
                action = route
                if route==2:
                    after = terminal(post,x,sig['trial'][i,j,t])
                    close(after,sig['after'][i,j,t])
                    action = int(after.argmax())
                    stats[name]['probes'] += 1
                EQ(row[:2],(route,action))
                stats[name]['choices'] += 1
                if name!='full':
                    continue
                if t>=2 and row[2]<9:
                    weights.append(np.stack((att[:,:t-1].sum(1),att[:,t-1],att[:,3]),axis=1))
                valid = bool(events[:t,9].any())
                assert valid==data['local_valid'][i,t]
                if not valid:
                    continue
                alt_scores,_ = forward(w,x,events[:t],'mask')
                r = int(alt_scores.argmax()) if row[2]<9 else 0
                a = r
                if r==2:
                    checked['enter_trial'] += int(route!=2)
                    a = int(data['panel_act'][i,t])
                    assert a in (0,1)
                    if route==2:
                        trial = sig['trial'][i,j,t]
                        assert a==int(terminal(post,x,trial).argmax())
                        checked['terminal_recalculated'] += 1
                EQ(data['local_action'][i,t],[(route,action),(r,a)])
                checked['choices'] += 1
                checked['changed'] += int((r,a)!=(route,action))
    return dict(policies=stats,masked=checked,eligible_two_or_more=len(weights),
                full_attention=np.mean(weights,axis=0).tolist() if weights else None)


def run(root,out):
    result = {'inputs':{}}
    def read(name):
        path = root/(name+'.npz')
        result['inputs'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as z:
            return {k:z[k] for k in z.files}
    model = read('models')
    def part(prefix):
        return {k.removeprefix(prefix):v for k,v in model.items() if k.startswith(prefix)}
    for cohort in ('test','confirm'):
        result[cohort] = inspect(read(cohort),read(cohort+'-signals'),
                                  part('prior_'),part('terminal_'))
        print(cohort,result[cohort]['masked'])
    with out.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B memory18.py LIFE_RESULTS NEW_MEMORY_JSON')
    run(*map(Path,sys.argv[1:]))
