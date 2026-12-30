"""Reconstruct choices from the recorded prefix only, using independent PyTorch GRU cells."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student
import torch

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
eq = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0.,atol=1.e-12)


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def models(weights):
    cells = []
    for i in range(3):
        q = {k[3:]:torch.tensor(v) for k,v in weights.items() if k.startswith(f'm{i}_')}
        cell = torch.nn.GRUCell(q['W'].shape[0],32,dtype=torch.float64)
        cell.load_state_dict(dict(weight_ih=q['W'].T,weight_hh=q['U'].T,bias_ih=q['b'],bias_hh=q['c']))
        cells.append((cell,q['V'],q['e']))
    return cells


def evaluate(cells,x,h):
    obs = torch.from_numpy(x)
    new,answers = [],[]
    for (cell,V,e),state in zip(cells,h,strict=True):
        u = cell(obs,state)
        val = u@V+e
        val[:,:4] = torch.sigmoid(val[:,:4])
        val[:,4:] *= .01
        new.append(u)
        answers.append(val)
    return torch.stack(new),torch.stack(answers).mean(0).numpy()


def route(scores,t):
    return 2+np.where(scores[:,1]==scores[:,2],(t//3)%2,scores[:,2]>scores[:,1])


def audit_mode(d,probe,mode,cells,cut):
    j = list(d['modes']).index(mode)
    path = d['route'][...,j]
    n = len(path)*12
    a = np.zeros(n,int)
    budget = np.full(n,16)
    last = np.zeros(n,int)
    cost = np.zeros(n)
    old = np.full(n,-1)
    reply = old.copy()
    state = torch.zeros((len(cells),n,32),dtype=torch.float64)
    fast,slow,z = np.zeros((n,2)),np.zeros((n,2)),np.zeros(n)
    row = np.arange(n)
    width = np.repeat(d['width'],12)
    for t in range(48):
        def read(k):
            return d[k][:,:,t].reshape((n,)+d[k].shape[3:])
        if mode=='nohistory':
            state.zero_()
            last = old = np.full(n,-1)
        if mode in ('nohistory','nofeedback'):
            cost = np.zeros(n)
            reply = np.full(n,-1)
        cue,alarm = read('cue'),read('alarm')
        agree = np.where(cue==reply,1.,-1.)
        for address in range(2):
            ix = (last==address+2)&(reply!=-1)
            fast[ix,address] = (fast[ix,address]+agree[ix])/2
            slow[ix,address] = .8*slow[ix,address]+.2*agree[ix]
        error = np.minimum(cost*50,3)
        z = .7*z+.3*error
        kind = np.select([a==0,a<7],[-1,0],a-6)
        one = lambda y: np.eye(4)[y,:3]
        x = np.column_stack((5*alarm,8*np.linalg.norm(alarm,axis=1),10*read('sigma'),
                             one(kind),one(cue),one(old),one(reply),np.eye(5)[last,:4],
                             width/6,a==1+read('loc'),kind==cue,(cue==old)&(cue!=-1),
                             (cue==reply)&(reply!=-1),error,fast,slow,z))
        if mode=='full':
            idx = np.flatnonzero(probe['at']==t)
            selected = idx[:,None]*12+np.arange(4)
            close(x[selected],probe['x'][idx])
            close(state.numpy()[:,selected].transpose(1,2,0,3),probe['h'][idx])
        state,y = evaluate(cells,x,state)
        if mode=='full':
            close(y[:,:3],read('pred'))
            close(y[:,3],read('pred_change'))
        if mode=='nohistory':
            close(y[:,:3],read('blind_pred'))
        choice = route(y,t)
        if mode in ('alwaysA','alwaysB','alternate'):
            choice.fill(dict(alwaysA=2,alwaysB=3,alternate=2+t//3%2)[mode])
        if mode=='ema':
            choice = route(np.c_[z,fast],t)
        use = t%3==0
        if mode=='free':
            use = (budget>0)&(np.minimum(0.,y[:,4])-y[row,choice+3]>cut)
        q = np.where(use,choice,((t>0)&(y[:,4]<0)).astype(int))
        eq(q,path[:,:,t].ravel())
        budget -= q>=2
        old,last = cue,q
        a = np.where(q==0,a,read('proposal')[row,q])
        eq(a,read('action')[:,j])
        reply = np.full(n,-1)
        ix = q>=2
        reply[ix] = read('diag')[ix,q[ix]-2]
        cost = read('loss')[row,a]
    assert (budget>=0).all()
    if mode!='free':
        eq(budget,0)


def transplant(cells,p):
    choices = {}
    for inputs in (0,2):
        for hidden in (0,2):
            x = p['x'][:,inputs:inputs+2].reshape(256,-1)
            h = p['h'][:,hidden:hidden+2].reshape(256,3,32).transpose(1,0,2)
            _,y = evaluate(cells,x,torch.tensor(h))
            q = (route(y,np.repeat(p['at'],2))-2).reshape(128,2)
            if inputs==0:
                close(y[:,1:3].reshape(128,2,2),p['scores'][:,:,hidden//2])
                eq(q,p['channel'][:,:,hidden//2])
            choices[inputs,hidden] = (q!=[0,1]).mean(1)
    return choices


def verify_stats(d,panel,swap):
    from scipy.stats import ttest_1samp
    check = {}
    actual = d['cause'][:,:,::3,None]==d['diag'][:,:,::3]
    brier = lambda x: ((actual-x)**2).mean((1,2,3))
    loss = brier(d['pred'][:,:,::3,1:])
    close(loss.mean(),panel['Brier']['full'])
    for name,v in [('prior',.62),('nohistory',d['blind_pred'][:,:,::3,1:])]:
        check['brier_'+name] = brier(v)-loss
        close(brier(v).mean(),panel['Brier'][name])
    def correct(j):
        a,b = np.moveaxis(actual,-1,0)
        return np.where(d['route'][:,:,::3,j]==2,a,b).mean((1,2))
    eq(d['route'][...,8],0)
    eq(d['action'][...,8],0)
    for i,k in enumerate(d['modes']):
        close(d['J'][...,i].mean(),panel['J'][k])
        close(d['J'][...,i].mean((0,2)),panel['means'][k])
        close((d['route'][...,i]>=2).sum(2).mean(0),panel['purchases'][k])
        if i not in (7,8):
            close(correct(i).mean(),panel['correct'][k])
        if i in (3,4):
            check['correct_'+k] = correct(0)-correct(i)
        if i in (3,4,5,6):
            check['J_'+k] = (d['J'][...,i]-d['J'][...,0]).mean((1,2))
    check['hidden'] = swap[0,2]-swap[0,0]
    assert set(check)==set(panel['tests'])
    probs = {k:ttest_1samp(a,0.).pvalue for k,a in check.items()}
    maxp = 0.
    passed = {}
    for i,k in enumerate(sorted(check,key=probs.get)):
        r = panel['tests'][k]
        x = check[k]
        half = student.ppf(.975,127)*x.std(ddof=1)/np.sqrt(128)
        series = np.array([a.mean() for a in np.split(x,4)])
        close(series,r['series'])
        maxp = max(maxp,min(1.,probs[k]*(9-i)))
        close([x.mean(),x.mean()-half,x.mean()+half,maxp],[r['mean'],r['low'],r['high'],r['holm']])
        passed[k] = (x.mean()>half and maxp<=.05 and (series>0).sum()>=3)
        assert r['passed']==passed[k]
    wins = sum(d['J'][...,i].mean()<d['J'][...,4].mean() for i in (9,10,11))
    assert wins==panel['seed_wins']
    assert panel['primary']==all(v for k,v in passed.items() if k.startswith(('correct','brier')))
    assert panel['practical']==(all(passed.values()) and wins>=2)


@torch.no_grad()
def main(root):
    w = load(root/'models.npz')
    calibration = load(root/'calibration.npz')
    assert w['cut']==calibration['grid'][calibration['J'].mean((1,2)).argmin()]
    cells = models(w)
    summary = json.loads((root/'summary.json').read_text())
    for name in ('test','confirm'):
        d = load(root/(name+'.npz'))
        p = load(root/(name+'-probe.npz'))
        eq(p['at'],3*((d['bounds'][:,0]+11)//3))
        for mode in d['modes']:
            if mode!='hold':
                nets = [cells[int(mode[-1])-1]] if mode.startswith('seed') else cells
                audit_mode(d,p,mode,nets,w['cut'])
        swap = transplant(cells,p)
        verify_stats(d,summary[name],swap)
        print(name,'all decisions, prefixes, forecasts, transplants and 9 paired tests verified')
        print('Share voting for the other sensor at fixed probe time, by (input,hidden) source')
        print({k:float(v.mean()) for k,v in swap.items()})
    assert summary['passed']==all(summary[k]['practical'] for k in ('test','confirm'))


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B audit24.py RESULTS')
    main(Path(sys.argv[1]))
