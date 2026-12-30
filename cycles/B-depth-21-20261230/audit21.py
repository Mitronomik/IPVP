"""Audit stored B-depth-21 trials without simulator, optimizer or source data."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import t as student

MODES = ('full','nograph','nogrow','N','R','K')
eq = np.testing.assert_array_equal


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-10,atol=1.e-13)


def read(path):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def panel(path,base):
    pieces = [read(path/f'{s}.npz') for s in range(base,base+4)]
    d = {k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]}
    eq(d['seeds'],[(s,i) for s in range(base,base+4) for i in range(32)])
    return d


def utility(records,a):
    k = (records[...,0]*.8+records[...,1]*.2+records[...,2]/2e9).mean(-1)
    return k+.01*((a==2)|(a==4))


def check_spend(records,a,n):
    assert np.isfinite(records).all() and (records>=0).all()
    m = n+3*(a>=3)
    assert np.isin(m,[3,6,9]).all()
    p = 1200*m*(m+6)
    for j in range(4):
        fee = 12000*(j==0)
        updates = np.where(a==0,0,(810000-fee)//p)
        eq(records[...,j,3],updates)
        eq(records[...,j,2],updates*p+fee)


def check_run(d,trained):
    a,n = d['action'],d['width']
    assert a.shape==(128,4,6) and np.isin(a,np.arange(5)).all()
    assert np.isfinite(d['after']).all() and np.isfinite(d['x']).all()
    width = np.tile((3+3*(np.arange(128)%2))[:,None],(1,6))
    archive = np.full((128,6),-1)
    code = np.zeros((128,6,12))
    parent = np.repeat(d['start'][:,None],6,axis=1)
    for t in range(4):
        eq(n[:,t],width)
        eq(d['archive'][:,t],archive)
        eq(d['x'][:,t,:,17:29],code)
        eq(d['x'][:,t,:,29],archive>=0)
        eq(d['x'][:,t,:,0]*12,width)
        eq(d['ends'][:,t,0],parent[:,0])
        chose = a[:,t]
        keep = chose==0
        eq(d['after'][:,t][keep],parent[keep])
        parent = d['after'][:,t]
        acquired = (chose==2)|(chose==4)
        width = width+3*(chose>=3)
        archive[acquired] = t
        code[acquired] = d['x'][:,t,:,5:17][acquired]
        eq(d['ends'][np.arange(128),t,chose[:,0]],parent[:,0])
        eq(d['book'][np.arange(128),t,chose[:,0]],d['ledger'][:,t,0])
    check_spend(d['ledger'],a,n)
    for action in range(5):
        allowed = (n[:,:,0]<9)|(action<3)
        book = d['book'][:,:,action]
        ends = d['ends'][:,:,action]
        assert np.isnan(book[~allowed]).all() and np.isnan(ends[~allowed]).all()
        assert np.isfinite(ends[allowed]).all()
        check_spend(book[allowed],np.full(allowed.sum(),action),n[:,:,0][allowed])
    for i,mode in enumerate(MODES[:2]):
        w = {k[len(mode)+1:]:v for k,v in trained.items() if k.startswith(mode+'_')}
        z = (d['x']-w['center'])/w['scale']
        if i:
            z[...,-8:] = 0.
        f = np.tanh(z@w['a']+w['b'])
        pred = (f@w['c']+w['d'])*w['sd']+w['mu']
        close(pred,d['forecast'][...,i,:])
    for i in range(3):
        v = d['forecast'][:,:,i,int(i==1)]
        x,y,u,w = np.moveaxis(v,-1,0)
        score = np.stack([np.zeros_like(x),x,y-.01,x+u,y+w-.01],axis=-1)
        score[...,-2:] = np.where((n[:,:,i:i+1]<9)&(i!=2),score[...,-2:],-np.inf)
        eq(score.argmax(-1),a[:,:,i])
    eq(a[:,:,3:],np.broadcast_to([2,1,0],a[:,:,3:].shape))


def check_effects(data,trained,info):
    a = data['action']
    path = utility(data['ledger'],a)
    book = utility(data['book'],np.arange(5))
    valid = data['width'][:,:,0]<9
    errors = np.empty((128,3,2))
    loc = np.empty((128,4))
    state = np.empty((128,4),int)
    for i in range(128):
        line = []
        modes = list(zip(data['law'][i],data['motor'][i]))
        for t in range(4):
            state[i,t] = (0 if t==0 else 1 if modes[t]==modes[t-1] else 3 if modes[t]==modes[0] else 2)
            v = data['forecast'][i,t,0]
            key = np.argmax([0,v[0,0],v[0,1]-.01])
            loc[i,t] = book[i,t,key]-path[i,t,0]
            if valid[i,t]:
                actual = book[i,t,1:3]-book[i,t,3:5]
                reference = trained['baseline'][data['width'][i,t,0]//3-1]
                line.append((np.vstack([reference,v[:,2:]])-actual)**2)
        errors[i] = np.mean(line,axis=0)
    for i,k in enumerate(('width','full','nograph')):
        close(np.sqrt(errors[:,i].mean(0)),info['rmse'][k])
    diff = errors[:,0]-errors[:,1]
    expected = dict(archive=diff[:,0],new=diff[:,1],local=loc.mean(1),
                    graph_forecast=(errors[:,2]-errors[:,1]).mean(1))
    for k,j in [('no_growth',2),('no_graph',1),('always_N',3)]:
        expected[k]=(path[:,:,j]-path[:,:,0]).mean(1)
    checks = info['tests']
    assert set(checks)==set(expected)
    probs = {}
    for k,v in expected.items():
        r = checks[k]
        mu,se = v.mean(),v.std(ddof=1)/np.sqrt(128)
        probs[k] = 2*student.sf(abs(mu)/se,127) if se else float(mu==0.)
        tail = student.isf(.025,127)*se
        close([mu,mu-tail,mu+tail,probs[k]],[r[key] for key in ('mean','low','high','p')])
        close([block.mean() for block in np.split(v,4)],r['series'])
        eq(int((v>0).sum()),r['positive'])
    bound = 0.
    passed = {}
    for j,k in enumerate(sorted(probs,key=probs.get)):
        bound = min(1.,max(bound,(7-j)*probs[k]))
        close(bound,checks[k]['holm'])
        passed[k]=bound<=.05 and checks[k]['low']>0 and sum(x>0 for x in checks[k]['series'])>=3
        eq(passed[k],checks[k]['passed'])
    old = data['ledger'][...,1].mean((0,1,3))
    for j,m in enumerate(MODES):
        eq(np.bincount(a[:,:,j].ravel(),minlength=5),info['counts'][m])
        close(path[:,:,j].mean(),info['J'][m])
        close(old[j],info['old'][m])
    g = a[:,:,0]>=3
    lines = g.any(1).sum()
    eq(lines,info['growth_lines'])
    safe = old[0]<=old[2]+.002
    eq(safe,info['safe'])
    eq(passed['archive'] and passed['new'],info['primary'])
    eq(all(passed.values()) and lines>=12 and safe,info['practical'])
    oracle = np.nanargmin(book,axis=-1)
    for idx,k in enumerate(('first','repeat','changed','returning','all')):
        mask = state==idx if k!='all' else np.ones_like(g)
        r = info['groups'][k]
        keep = g&mask
        j = book[keep][np.arange(keep.sum()),a[:,:,0][keep]-2]
        saving = j-path[:,:,0][keep]
        exp = dict(n=mask.sum(),eligible=valid[mask].sum(),choose=keep.sum(),
                   helped=(saving>0).sum(),hurt=(saving<0).sum(),oracle=(oracle[mask]>=3).sum(),
                   missed=((oracle[mask]>=3)&~g[mask]).sum(),right=(oracle[keep]==a[:,:,0][keep]).sum())
        for key,z in exp.items():
            eq(z,r[key])
        if mask.any():
            close((path[:,:,0][mask]-np.nanmin(book[mask],axis=-1)).mean(),r['mean_regret'])


def audit(path):
    report = json.loads((path/'summary.json').read_text())
    eq(report['modes'],MODES)
    eq(report['actions'],['K','R','N','GR','GN'])
    trained = read(path/'training.npz')
    eq(trained['x'].shape,(3328,38))
    eq(np.isfinite(trained['y']).sum(0),[3328,3328,2390,2390])
    for i,n in enumerate((3,6)):
        close(trained['baseline'][i],trained['y'][trained['x'][:,0]==n/12,2:].mean(0))
    for name,base in [('test',213101),('confirm',213201)]:
        d = panel(path,base)
        check_run(d,trained)
        check_effects(d,trained,report[name])
        print(name,'128 paths x 6 policies, 512 full choices, archives, budgets, forecasts and 7 contrasts verified')
    eq(report['passed'],report['test']['practical'] and report['confirm']['practical'])


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B audit21.py RESULTS')
    audit(Path(sys.argv[1]))
