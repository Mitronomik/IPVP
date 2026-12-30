"""Recreate discount payoffs, selection networks and every gate without importing the simulation."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t


def read(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def output(weights,x):
    norm = ((x-weights['x_mean'])/weights['x_std']).astype(np.float32)
    hidden = np.tanh(norm @ weights['0.weight'].T+weights['0.bias'])
    return (hidden @ weights['2.weight'].T+weights['2.bias'])*weights['y_std']+weights['y_mean']


def subset(d,tag):
    return {k[len(tag)+1:]:v for k,v in d.items() if k.startswith(tag+'_')}


def equal(a,b,epsilon=1e-10):
    np.testing.assert_allclose(a,b,rtol=0.,atol=epsilon)


def design(d,prices):
    # W, history, channel, log access, final price, feature.
    base = np.concatenate((d['x'],d['a']),axis=-1)
    z = np.empty((*d['signal'].shape[:3],2,len(prices),20))
    z[...,:17] = base[:,:,None,None,None,:]
    z[...,19] = prices
    z[:,:,:,0,:,17:19] = d['signal'][:,:,:,None,:]
    z[:,:,:,1,:,17:19] = [0.,1.]
    return z


def gains(data,prices):
    u = data['totals'].copy()
    assert u.shape[2] in (1,3)
    assert np.all(u[:,:,:,2:,0,3]==128)
    equal(u[...,2],.01*60/288*u[...,3])
    for c in range(3,u.shape[3]):
        equal(u[:,:,:,2,0],u[:,:,:,c,0])
    rows = []
    for p in prices:
        cost = u[...,:3].sum(-1)
        cost[:,:,:,2:,0] += (p-1)*u[:,:,:,2:,0,1]
        loss = ((cost[...,0:1]+cost[...,1:])/np.array([256,4224])).mean(2)
        alt = np.where(data['a'],loss[:,:,1],loss[:,:,0])
        rows.append(alt[:,:,None]-loss[:,:,2:])
    return np.repeat(np.stack(rows,axis=3)[:,:,:,None],2,axis=3)


def verify_model(seed,lock):
    parent = Path(__file__).resolve().parents[1]
    path = parent/'B-depth-12-20261229'
    if not path.exists():
        path = parent/'depth12'
    model = path/'results'/f'model{seed-2000}.npz'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==lock['selector_digest']
    old = subset(read(model),'split')
    weights = subset(lock,'model')
    for key,v in old.items():
        np.testing.assert_array_equal(v,lock['archive_'+key])
    train,cal = subset(lock,'train'),subset(lock,'cal')
    for j,d in enumerate((train,cal,lock)):
        np.testing.assert_array_equal(d['source'],1000*seed+100*j+np.arange(2)*10)
        raw = output(old,d['x'])
        equal(raw,d['archive_raw'],2e-5)
        pred = (raw+old['shift']).reshape(*raw.shape[:-1],2,3)
        f,p = (pred[...,:1]+pred[...,1:]).transpose(2,0,1,3)
        f = np.where(d['free'][...,None]==lock['global_bias'],0.,f)
        np.testing.assert_array_equal(f>0,d['a'])
        np.testing.assert_array_equal(np.argmax(np.stack((np.zeros_like(f),f,p)),axis=0),d['old'])
    q = [1.,.5,.1]
    for k,z in [('x',design(train,q)),('y',gains(train,q))]:
        a=z.reshape(-1,z.shape[-1])
        equal(a.mean(0),weights[k+'_mean'])
        equal(a.std(0).clip(min=1e-10),weights[k+'_std'])
    equal((gains(cal,q)-output(weights,design(cal,q))).mean((0,1,2,3,4)),weights['shift'],1e-7)
    q.append(.3)
    simple=gains(cal,q).mean((0,1,2,3))
    equal(simple,weights['calibration_gain'])
    np.testing.assert_array_equal(simple>0,lock['simple'])
    pred = output(weights,design(lock,q))+weights['shift']
    equal(pred,lock['predicted'],1e-7)
    np.testing.assert_array_equal(pred>0,lock['buy'])
    assert np.isfinite(pred).all()
    for channel in (1,2):
        np.testing.assert_array_equal(lock['predicted'][:,:,0,1],lock['predicted'][:,:,channel,1])
    return float(np.max(np.abs(pred-lock['predicted'])))


def contrasts(x,g,baseline):
    # Carry the first transaction forward until termination. Only refused
    # episodes may change action. Conditional groups are constructed explicitly.
    terminal = x[...,:1,:]
    executed = np.where(terminal,g[...,:1,:],np.where(x,g,0))
    second = ~terminal & x
    assert not second[...,0,:].any()
    prefix = executed[...,:1,:]
    slices = []
    mixed = 0
    for w in range(2):
        for log in range(2):
            for price in range(3):
                for horizon in range(2):
                    use = (w,slice(None),slice(None),log,price,horizon)
                    valid = ~terminal[w,:,:,log,0,horizon]
                    if not valid.any():
                        continue
                    m = second[use][valid].astype(float)
                    y = g[use][valid]
                    mixed += int(m.min()!=m.max())
                    slices.append(np.sum((m-m.mean())*y))
    deep = np.array([False,False,True])[:,None]
    short = np.array([[False,False],[True,False],[True,False]])
    out = dict(decline=(prefix-g[...,:1,:]).mean(),cheap=executed[...,2,:].mean(),
               reopen=(executed[...,2,:]-prefix[...,0,:]).mean(),permuted=sum(slices)/g.size)
    for k,a in [('off',False),('deep',deep),('short',short),('cal',baseline[:3])]:
        out[k] = (executed-np.where(a,g,0)).mean()
    can = (g[...,0,:]<0)&(g[...,2,:]>0)
    return dict(eligible=int(can.sum()),correct=int((can&second[...,2,:]).sum()),mixed=mixed,**out)


def test_groups(summary,lines):
    verdict = []
    for name in ('main','practical'):
        group = summary['families'][name]
        assert len(group)==4
        pvalues = {}
        for k,r in group.items():
            a = np.array([row[k] for row in lines])
            equal(r['paired'],a)
            assert int((a>0).sum())==r['positive']
            se = a.std(ddof=1)/np.sqrt(13)
            p = 2*t.sf(abs(a.mean())/se,12) if se else float(a.mean()==0)
            bounds = a.mean()+t.ppf([.025,.975],12)*se
            equal([r['p'],r['mean'],r['low'],r['high']],[p,a.mean(),*bounds])
            pvalues[k]=p
        running=0.
        for i,k in enumerate(sorted(pvalues,key=pvalues.get)):
            running = min(1.,max(running,(4-i)*pvalues[k]))
            equal(group[k]['adj'],running)
            assert group[k]['passed']==(running<=.05 and group[k]['low']>0)
        verdict.append(all(r['passed'] for r in group.values()))
    mixed=sum(x['mixed'] for x in lines)
    covered=min(x['eligible'] for x in lines)>=30
    won=sum(2*x['correct']>x['eligible'] for x in lines)
    assert (mixed,covered,won)==(summary['mixed'],summary['covered'],summary['won'])
    ok=verdict[0] and mixed>0 and covered and won>=10
    assert summary['primary']==ok
    assert summary['practical']==(ok and verdict[1] and np.mean([r['off'] for r in lines])>=.0001)


def audit(folder):
    summary = json.loads((folder/'summary.json').read_text())
    with (folder/'lines.csv').open() as stream:
        lines = list(csv.DictReader(stream))
    assert len(lines)==13
    seen=set()
    errors=[]
    scores=[]
    for j,s in enumerate(range(54001,54014)):
        lock=read(folder/f'lock{s}.npz')
        data={**lock,**read(folder/f'line{s}.npz')}
        for row in (subset(lock,'train'),subset(lock,'cal'),data):
            for key in ('past_digest','digest'):
                for digest in row[key].flat:
                    assert digest not in seen
                    seen.add(digest)
        errors.append(verify_model(s,lock))
        buy = lock['buy'][:,:,:2,:,:3]
        delta = gains(data,[1.,.5,.1])[:,:,:2]
        row=contrasts(buy,delta,lock['simple'])
        assert s==lock['seed']==int(lines[j]['seed'])
        for key,value in row.items():
            equal(value,float(lines[j][key]))
        scores.append(row)
    test_groups(summary,scores)
    return dict(lines=len(errors),disjoint_digests=len(seen),max_forecast_gap=max(errors),
                max_allowed_gap=1e-7,network_decisions='identical',prices=[1.,.5,.1,.3],
                first_and_second_decisions='verified',contrasts=8,verdicts='consistent')


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit('python3 -B audit14.py RESULTS')
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
