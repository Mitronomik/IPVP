"""B-depth-14: decline the original offer and decide whether to take a later one."""
import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
import torch

OLD = Path(__file__).resolve().parents[1]/'B-depth-13-20261230'
if not OLD.exists():
    OLD = OLD.parent/'depth13'
sys.path.insert(0,str(OLD))
import depth13 as old

engine = old.engine
SEEDS = tuple(range(54001,54014))
PRICES = np.array([1.,.5,.1,.3])
DEN = old.DEN
FAMILIES = {'main':('decline','cheap','reopen','permuted'),
            'practical':('off','deep','short','cal')}


def returns(totals,a,prices):
    # Resources are discounted only in the first 128 observations of the package.
    t = totals.mean(2)
    assert np.all(t[:,:,2:,0,3]==128)
    np.testing.assert_array_equal(t[:,:,2:,0],np.broadcast_to(t[:,:,2:3,0],t[:,:,2:,0].shape))
    np.testing.assert_allclose(t[...,2],old.prev.FEE*t[...,3],rtol=0,atol=1.e-12)
    full,parts = old.unpack(totals)
    delta = np.stack([parts[:,:,2:,:,i]-old.select(parts[...,i],a)[:,:,None] for i in range(3)],axis=-1)
    costs = np.repeat(delta[:,:,:,None],len(prices),axis=3)
    costs[...,1] -= t[:,:,2:,0,1,None,None]*(1.-prices[:,None])/DEN
    diff = -costs.sum(-1)
    agree = full[:,:,2:]-old.select(full,a)[:,:,None]
    np.testing.assert_allclose(diff[:,:,:,0],agree,rtol=0,atol=1.e-12)
    # Episode outcomes are identical in the two access conditions.
    return np.repeat(diff[:,:,:,None],2,axis=3),np.repeat(costs[:,:,:,None],2,axis=3)


def inputs(data,prices,code=0.):
    # The independent supplementary log can have no observed records.
    common = np.concatenate((data['x'],data['a']),axis=-1)
    signal = data['signal']
    absent = np.full_like(signal,code)
    absent[...,1] = 1.
    observed = np.stack((signal,absent),axis=3)
    masked = np.where(observed[...,1:2]>0,0.,observed[...,0:1])
    shape = (*observed.shape[:-1],len(prices))
    return np.concatenate([np.broadcast_to(common[:,:,None,None,None],(*shape,17)),
        np.broadcast_to(masked[...,None,:],(*shape,1)),
        np.broadcast_to(observed[...,None,1:2],(*shape,1)),
        np.broadcast_to(prices[:,None],(*shape,1))],axis=-1)


def fit(seed,training,calibration):
    def xy(z):
        target = returns(z['totals'],z['a'],PRICES[:3])[0]
        return inputs(z,PRICES[:3]).reshape(-1,20),target.reshape(-1,2)
    x,y = xy(training)
    cx,cy = xy(calibration)
    state = {}
    def normalize(v,name):
        m,s = v.mean(0),v.std(0).clip(min=1e-10)
        state[name+'_mean'],state[name+'_std'] = m,s
        return torch.Tensor((v-m)/s)
    f,t = normalize(x,'x'),normalize(y,'y')
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(20,12),torch.nn.Tanh(),torch.nn.Linear(12,2))
    opt = torch.optim.Adam(net.parameters(),lr=.005)
    losses = []
    for _ in range(400):
        loss = (net(f)-t).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    net.requires_grad_(False).eval()
    state.update({k:v.numpy() for k,v in net.state_dict().items()})
    state['loss'] = np.array(losses)
    state['shift'] = (cy-old.raw(net,state,cx)).mean(0)
    # Evaluate the fixed calibration policy at the extra price only after fitting the network.
    gains = returns(calibration['totals'],calibration['a'],PRICES)[0]
    state['calibration_gain'] = gains.mean(axis=(0,1,2,3))
    return net,state


def policy(net,state,exam):
    x = inputs(exam,PRICES)
    for code in (-1.,1.):
        np.testing.assert_array_equal(x,inputs(exam,PRICES,code))
    # No later offer is passed to the first decision.
    def quote(k):
        q = inputs(exam,PRICES[k:k+1])
        np.testing.assert_array_equal(q,x[...,k:k+1,:])
        return (old.raw(net,state,q)+state['shift'])[...,0,:]
    first = quote(0)
    late = np.stack([quote(k) for k in range(4)],axis=-2)
    assert np.isfinite(late).all()
    np.testing.assert_array_equal(first,late[...,0,:])
    np.testing.assert_array_equal(late[:,:,0,1],late[:,:,1,1])
    np.testing.assert_array_equal(late[:,:,0,1],late[:,:,2,1])
    return dict(predicted=late,buy=late>0,simple=state['calibration_gain']>0)


def sequence(buy,gain):
    assert buy.shape==gain.shape and buy.dtype==bool
    first = buy[...,:1,:]
    resume = ~first&buy
    assert not resume[...,0,:].any()
    net = first*gain[...,:1,:]+resume*gain
    return first,resume,net


def shuffle(first,resume):
    # Eligible refusals within world, access, price and horizon.
    count = (~first).sum((1,2),keepdims=True)
    total = resume.sum((1,2),keepdims=True)
    assert not (first&resume).any()
    rho = np.where(first,0.,total/count.clip(min=1))
    np.testing.assert_allclose(rho.sum((1,2),keepdims=True),total,rtol=0,atol=1.e-10)
    mixed = int(np.count_nonzero((total>0)&(total<count)))
    return rho,mixed


def measure(s,data,totals):
    gain,cost = returns(totals,data['a'],PRICES)
    buy = data['buy']
    first,resume,net = sequence(buy,gain)
    main = np.s_[:,:,:2,:,:3,:]
    first0 = first[:,:,:2]
    g,r,z = gain[main],resume[main],net[main]
    rho,mixed = shuffle(first0,r)
    deep = PRICES[:3,None]==.1
    short = (PRICES[:3,None]<1.)&np.array([True,False])
    panels = dict(decline=z[...,0,:]-g[...,0,:],cheap=z[...,2,:],
                  reopen=r[...,2,:]*g[...,2,:],permuted=(r-rho)*g,
                  off=z,deep=z-deep*g,short=z-short*g,cal=z-data['simple'][:3]*g)
    eligible = (g[...,0,:]<0)&(g[...,2,:]>0)
    row = dict(seed=s,eligible=int(eligible.sum()),correct=int((r[...,2,:]&eligible).sum()),
               mixed=mixed,**{k:float(v.mean()) for k,v in panels.items()})
    actual = first[...,None]*cost[...,:1,:,:]+resume[...,None]*cost
    np.testing.assert_allclose(net,-actual.sum(-1),rtol=0,atol=1.e-12)
    expanded = np.broadcast_to(first,buy.shape)
    executed = expanded|resume
    arrays = dict(first=expanded,second=resume,quote=buy,good=executed&(net>0),
                  bad=executed&(net<0),missed=~executed&(gain>0),stay=~executed&(gain<0),
                  expensive_bad=gain[...,:1,:]<0,
                  wise_stop=(gain[...,:1,:]<0)&~first,
                  opportunities=(gain[...,:1,:]<0)&(gain>0),
                  successful=(gain[...,:1,:]<0)&(gain>0)&resume,
                  gross=gain,net=net,mse=actual[...,0],spend=actual[...,1],fee=actual[...,2])
    records=[]
    for i,w in enumerate(old.WORLDS):
        for j,c in enumerate(old.CHANNELS):
            for k,log in enumerate(('present','absent')):
                for l,price in enumerate(PRICES):
                    for m,h in enumerate(engine.HORIZONS):
                        x = dict(seed=s,world=w,channel=c,journal=log,price=price,horizon=int(h),n=len(buy[i]))
                        for name,a in arrays.items():
                            v = a[i,:,j,k,l if a.shape[-2]>1 else 0,m]
                            x[name] = int(v.sum()) if a.dtype==bool else float(v.mean())
                        records.append(x)
    return row,records


def summarize(rows,events):
    families = {label:old.prev.holm({k:old.interval([x[k] for x in rows]) for k in keys})
                for label,keys in FAMILIES.items()}
    passed = {label:all(r['passed'] for r in group.values()) for label,group in families.items()}
    covered = all(x['eligible']>=30 for x in rows)
    won = sum(2*x['correct']>x['eligible'] for x in rows)
    mutable = sum(x['mixed'] for x in rows)
    primary = passed['main'] and covered and won>=10 and mutable>0
    practical = primary and passed['practical'] and families['practical']['off']['mean']>=.0001
    extra = {}
    for value in PRICES:
        records = [r for r in events if r['price']==value and r['channel']!='partial']
        counts = {k:sum(r[k] for r in records) for k in
                  ('first','second','quote','good','bad','missed','stay','opportunities','successful','expensive_bad','wise_stop')}
        net = old.interval([np.mean([r['net'] for r in records if r['seed']==s['seed']]) for s in rows])
        extra[str(value)] = dict(n=sum(int(r['n']) for r in records),net=net,**counts)
    return dict(primary=primary,practical=practical,covered=covered,won=won,mixed=mutable,
                families=families,by_price=extra)


def run(folder,verify=False,smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    engine.d5.prev.setup()
    if not verify:
        folder.mkdir(exist_ok=False)
    tests,events = [],[]
    for i,seed in enumerate(SEEDS):
        if smoke:
            seed += 900000
        def save(tag,values):
            old.prev.d10.save_npz(folder/f'{tag}{seed}.npz',values,verify)
        w,selector,meta = old.models(i)
        train_set,cal,exam = [old.prepare(seed,j,3 if smoke else n,w,selector)
                              for j,n in enumerate((64,32,64))]
        for panel in [train_set,cal]:
            panel.update(old.outcomes(panel,1,w))
        net,state = fit(seed,train_set,cal)
        exam.update(policy(net,state,exam))
        lock = dict(seed=np.array(seed),**meta,**exam)
        for tag,d in [('model',state),('archive',selector[1]),('train',train_set),('cal',cal)]:
            lock.update({tag+'_'+key:v for key,v in d.items()})
        save('lock',lock)
        result = old.outcomes(exam,3,w)
        save('line',result)
        line,extra = measure(seed,exam,result['totals'])
        tests.append(line)
        events.extend(extra)
        print(seed,'verified' if verify else 'complete',flush=True)
    summary = summarize(tests,events)
    versions = dict(python=platform.python_version(),machine=platform.machine(),
                    torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,
                    threads=torch.get_num_threads(),worlds=old.WORLDS,channels=old.CHANNELS,
                    prices=PRICES.tolist(),journal=['present','absent'],smoke=smoke,
                    actions=['G','F','Pclean','Pshuffled','Ppartial'],
                    horizons=engine.HORIZONS.tolist(),tariffs=old.prev.d10.T.tolist())
    for name,obj in [('summary',summary),('versions',versions)]:
        old.prev.d10.d9.save(folder/(name+'.json'),json.dumps(obj,indent=2,allow_nan=False)+'\n',verify)
    old.prev.d10.table(folder/'lines.csv',tests,verify)
    old.prev.d10.table(folder/'episodes.csv',events,verify)
    print({k:v for k,v in summary.items() if isinstance(v,bool)})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run(args.destination,args.verify,args.smoke)
