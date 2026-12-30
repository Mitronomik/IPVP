"""Check saved Life decisions using torch GRUCell and enumeration of possible replies."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_1samp
import torch

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
eq = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0.,atol=2.e-12)


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def models(weights):
    cells = []
    for i in range(3):
        q = {k[3:]:torch.tensor(v) for k,v in weights.items() if k.startswith(f'm{i}_')}
        cell = torch.nn.GRUCell(13,32,dtype=torch.float64)
        cell.load_state_dict(dict(weight_ih=q['W'].T,weight_hh=q['U'].T,bias_ih=q['b'],bias_hh=q['c']))
        cells.append((cell,q))
    return cells


def evaluate(cells,x,body,h):
    obs = torch.from_numpy(x)
    b = torch.from_numpy(body)
    new,answers,loss = [],[],[]
    for (cell,net),state in zip(cells,h,strict=True):
        u = cell(obs,state)
        val = (u@net['V']+net['e']).reshape(-1,3,36)
        new.append(u)
        answers.append(val.softmax(-1).reshape(-1,3,4,3,3))
        loss.append((torch.tanh(b@net['A']+net['a'])@net['D']+net['d']).reshape(-1,3,3))
    return torch.stack(new),torch.stack(answers).mean(0).numpy(),torch.stack(loss).mean(0).numpy()/100


def costs(risk,offer,active,loc,probability):
    # Three causes in absolute order. Add switch cost only for a real change.
    n = len(offer)
    row = np.arange(n)[:,None]
    raw = (risk*probability[:,:,None]).sum(1)
    target = np.where(offer==0,loc[:,None]+1,6+offer)
    extra = .00025*probability.sum(1,keepdims=True)
    return np.column_stack((np.zeros(n),np.where(active[:,None]==target,0.,raw[row,offer]+extra)))


def audit_mode(d,mode,cells):
    j = list(d['modes']).index(mode)
    n = len(d['width'])*12
    a = np.zeros(n,int)
    history = np.zeros((n,12))
    h = torch.zeros((len(cells),n,32),dtype=torch.float64)
    row = np.arange(n)
    width = np.repeat(d['width'],12)
    for t in range(8):
        def read(k):
            return d[k][:,:,t].reshape((n,)+d[k].shape[3:])
        if mode=='nohistory':
            h.zero_()
            history.fill(0.)
        m,s,loc,alarm = map(read,('cue','sensor','loc','alarm'))
        kind = np.select([a==0,a<7],[-1,0],a-6)
        body = np.column_stack((5*alarm,7*np.linalg.norm(alarm,axis=1),10*read('sigma'),
                                width/6,np.eye(4)[kind,:3],a==loc+1))
        x = np.column_stack((m==s,history))
        h,p,risk = evaluate(cells,x,body,h)
        # Reconstruct the correspondence from the class labels on each prefix.
        other = np.where(m!=s,s,(m+1)%3)
        labels = np.column_stack((m,other,3-m-other))
        absolute = labels.argsort(1)
        if mode=='full':
            close(p.sum((3,4)).mean(1),read('pre'))
        scores = np.zeros((n,3))
        for q in range(3):
            for r in range(3):
                joint = p[:,q,:,:,r]
                fault = joint.sum(2)
                weight = fault.sum(1,keepdims=True)
                scores[:,q] -= .002*(fault*np.log(fault/weight)).sum(1)
                if mode!='h25':
                    scores[:,q] += .004*np.minimum(fault[:,1],fault[:,3])
                marginal = np.take_along_axis(joint.sum(1),absolute,axis=1)
                offer = np.column_stack((m,s,labels[:,r]))
                scores[:,q] += costs(risk,offer,a,loc,marginal).min(1)
        if mode=='full':
            close(scores,read('scores'))
        if mode=='closed':
            scores[row,read('missing')] = np.inf
        choice = scores.argmin(1)
        if mode=='threshold':
            choice = 2*(m!=s).astype(int)
        fixed = dict(repeat=0,current=2,archive=1,alternate=[2,1][t%2],hold=0)
        if mode in fixed:
            choice.fill(fixed[mode])
        eq(choice,read('check')[:,j])
        reply = read('answer')[row,choice]
        posterior = p[row,choice,:,:,absolute[row,reply]]
        posterior /= posterior.sum((1,2),keepdims=True)
        forecast = posterior.sum(2)
        eq(forecast.argmax(1),read('verdict')[:,j])
        marginal = np.take_along_axis(posterior.sum(1),absolute,axis=1)
        offer = np.column_stack((m,s,reply))
        value = costs(risk,offer,a,loc,marginal)
        if mode=='full':
            close(forecast,read('post'))
            for q in range(3):
                y = read('answer')[:,q]
                sub = p[row,q,:,:,absolute[row,y]]
                sub /= sub.sum((1,2),keepdims=True)
                close(sub.sum(2),read('fork_post')[:,q])
                eq(sub.sum(2).argmax(1),read('fork_verdict')[:,q])
                hypot = np.column_stack((m,s,y))
                chosen = costs(risk,hypot,a,loc,np.take_along_axis(sub.sum(1),absolute,axis=1)).argmin(1)
                act = np.column_stack((a,np.where(hypot==0,loc[:,None]+1,hypot+6)))[row,chosen]
                close(read('loss')[row,act]+.0012+.00025*(a!=act),read('fork_J')[:,q])
            close(marginal,read('state'))
        close(forecast,read('posterior')[:,:,j])
        route = value.argmin(1)
        if mode=='forced':
            route = 1+value[:,1:].argmin(1)
        if mode=='hold':
            route.fill(0)
        eq(route,read('route')[:,j])
        acts = np.column_stack((a,np.where(offer==0,loc[:,None]+1,offer+6)))
        next_a = acts[row,route]
        eq(next_a,read('action')[:,j])
        err = read('loss')[row,next_a]
        close(err+.0012+.00025*(a!=next_a),read('J')[:,j])
        history = np.column_stack((np.eye(3)[choice],m==s,m==reply,s==reply,
                                   np.eye(4)[route],a!=next_a,np.minimum(25*err,4)))
        a = next_a


def verify_stats(d,r):
    diff = {}
    ix = np.isin(d['fault'][:,2:8],[1,3])
    true = np.eye(4)[d['fault'][:,2:8]]
    avg = lambda v:(v*ix).sum((1,2))/ix.sum((1,2))
    acc,brier = {},{}
    for j,k in enumerate(d['modes']):
        brier[k] = avg(((d['posterior'][:,2:8,:,:,j]-true)**2).sum(-1))
        acc[k] = avg(d['verdict'][:,2:8,:,j]==d['fault'][:,2:8])
        close(r['Brier'][k],brier[k].mean())
        close(r['accuracy'][k],acc[k].mean())
        close(r['J'][k],d['J'][...,j].mean())
        close(r['outside'][k],(d['check'][...,j]==d['missing']).mean())
        close(r['hold'][k],(d['route'][...,j]==0).mean())
        if k in ('closed','h25'):
            diff['acc_'+k] = acc['full']-acc[k]
            diff['brier_'+k] = brier[k]-brier['full']
        if k in ('closed','h25','threshold','current','alternate'):
            diff['J_'+k] = (d['J'][...,j]-d['J'][...,0]).mean((1,2))
    assert set(diff)==set(r['tests'])
    a = {k:ttest_1samp(v,0.) for k,v in diff.items()}
    bound = 0.
    passed = {}
    for j,k in enumerate(sorted(a,key=lambda k:a[k].pvalue)):
        x = diff[k]
        s = r['tests'][k]
        lo,hi = a[k].confidence_interval()
        bound = max(bound,min(1.,a[k].pvalue*(9-j)))
        close([x.mean(),lo,hi,a[k].pvalue,bound],[s[m] for m in ('mean','low','high','p','holm')])
        blocks = [v.mean() for v in np.split(x,4)]
        close(blocks,s['series'])
        passed[k] = lo>0 and bound<=.05 and sum(v>0 for v in blocks)>=3
        assert s['passed']==passed[k]
    wins = sum(r['J']['seed'+str(j)]<r['J']['closed'] for j in (1,2,3))
    assert r['seed_wins']==wins
    assert r['primary']==all(v for k,v in passed.items() if not k.startswith('J_'))
    assert r['practical']==(all(passed.values()) and wins>=2)


@torch.no_grad()
def main(root):
    cells = models(load(root/'models.npz'))
    summary = json.loads((root/'summary.json').read_text())
    for name in ('test','confirm'):
        d = load(root/(name+'.npz'))
        for mode in d['modes']:
            nets = [cells[int(mode[-1])-1]] if mode.startswith('seed') else cells
            audit_mode(d,mode,nets)
        verify_stats(d,summary[name])
        print(name,'all 172032 decisions, menu values, classifications, costs and nine contrasts verified')
    assert summary['passed']==all(summary[k]['practical'] for k in ('test','confirm'))


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B audit26.py RESULTS')
    main(Path(sys.argv[1]))
