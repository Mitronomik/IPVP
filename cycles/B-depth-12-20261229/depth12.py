"""B-depth-12. Can the selector usefully buy new evidence beyond its own history?"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
import scipy
from scipy.stats import t
import torch

OLD = Path(__file__).resolve().parents[1]/'B-depth-11-20261229'
if not OLD.exists():
    OLD = OLD.parent/'depth11'
sys.path.insert(0,str(OLD))
import depth11 as old

d10 = old.d10
NAMES = ('net','off','cold','joint','old','simple')
WORLDS = old.WORLDS
SEEDS = tuple(range(52001,52014))
DEN = old.DEN
FEE = .010*4*15/288


def stacked(rows):
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def free(score,paid_delta,b):
    # The candidate set cannot turn an unpaid row into a purchase.
    grid = np.sort(old.GRID[old.GRID>=b])
    assert grid[0]==b
    available = score>b
    reward = np.where(available,paid_delta,0.)
    assert np.isfinite(reward).all()
    curve = np.stack([((score>v)*reward).sum(1) for v in grid])
    return grid[curve.argmax(0)]


def visible(row):
    # No hidden label of an unbought resource crosses this boundary.
    mask = row['pay']
    return {**{k:row[k] for k in ('score','pay','e0','mse','hit')},
            'cost':np.where(mask,row['cost'],0.),
            'delta':np.where(mask,row['delta'],0.)}


def visible_input(a,b,threshold):
    f = free(b['score'],b['delta'],threshold)
    return np.column_stack((old.prefix(a),old.prefix(b),f-threshold)),f


def prefix(s,w,n,weights):
    rows,flags,profiles = [],[],[]
    for i,world in enumerate(('base',w)):
        d = old.block(s+i,world,n,64,*weights)
        price = old.d5.rng(s+i,91).choice(d10.T,n*64).reshape(n,64)
        mode = np.stack([(price==p).sum(1) for p in d10.T]).argmax(0)
        freq = d['pay'].sum(1)
        flags.extend([freq==0,freq==64])
        profiles.extend([mode,np.minimum(freq//16,3)])
        rows.append(d)
    x,f = visible_input(*map(visible,rows),weights[-1])
    sentinel = [{**r,**{k:np.where(r['pay'],r[k],np.nan) for k in ('delta','cost','error_saved')}} for r in rows]
    alt,g = visible_input(*map(visible,sentinel),weights[-1])
    np.testing.assert_array_equal(x,alt)
    np.testing.assert_array_equal(f,g)
    return dict(source=np.array(s),x=x,free=f,profile=np.column_stack(profiles).astype('int8'),
                edges=np.column_stack(flags),recent_score=rows[1]['score'].astype('float32'),
                recent_paid_delta=visible(rows[1])['delta'],
                past_digest=old.d5.digest(*(a for r in rows for a in r.values())))


def histories(seed,j,n,weights):
    return stacked([prefix(seed*1000+100*j+10*i,w,n,weights)
                    for i,w in enumerate(WORLDS[:3 if j==2 else 2])])


def costs(block,bias,probe):
    # Each row has a selected action under G, F and P.
    decisions = block['score'][:,None,:]>bias[...,None]
    if probe:
        decisions[:,2,:] = True
    savings = (block['error_saved'][:,None,:]*decisions)
    spend = block['cost'][:,None,:]*decisions
    def sums(u):
        return np.stack((block['e0'][:,:u].sum(-1)[:,None]-savings[...,:u].sum(-1),
                         spend[...,:u].sum(-1),FEE*decisions[...,:u].sum(-1),
                         decisions[...,:u].sum(-1)),axis=-1)
    return sums(128) if probe else np.stack((sums(128),sums(4096)),axis=-2)


def complete(s,w,f,weights):
    first = old.block(s,w,len(f),128,*weights)
    later = old.block(s+1,w,len(f),4096,*weights)
    paid = old.refit(first['score'],first['delta'])
    bias = np.column_stack((np.full(len(f),weights[-1]),f,paid))
    sums = np.concatenate((costs(first,bias,True)[:,:,None],costs(later,bias,False)),axis=-2)
    assert np.all(sums[:,2,0,3]==128)
    return dict(totals=sums,paid=paid,
                digest=old.d5.digest(*first.values(),*later.values()),
                probe_score=first['score'].astype('float32'),probe_delta=first['delta'])


def outcomes(data,copies,weights):
    results = []
    for i,s in enumerate(data['source']):
        rows = [complete(int(s)+2+2*r,WORLDS[i],data['free'][i],weights) for r in range(copies)]
        results.append({k:np.stack([row[k] for row in rows],axis=1 if rows[0][k].ndim else 0)
                        for k in rows[0]})
    return stacked(results)


def targets(totals):
    score = -totals[...,:3].sum(-1).mean(2)
    return score[...,1:,:]-score[...,:1,:]


def train(s,training,calibration,joint):
    def xy(dataset):
        delta = targets(dataset['totals'])
        if joint:
            delta = delta[...,:1]+delta[...,1:]
        return dataset['x'].reshape(-1,15),delta.reshape(-1,4 if joint else 6)
    x,y = xy(training)
    cx,cy = xy(calibration)
    state = {}
    def standard(a,name):
        m,v = a.mean(0),a.std(0).clip(min=1e-10)
        state[name+'_mean'],state[name+'_std'] = m,v
        return torch.Tensor((a-m)/v)
    f,tgt = standard(x,'x'),standard(y,'y')
    width = 9 if joint else 8
    torch.manual_seed(s)
    net = torch.nn.Sequential(torch.nn.Linear(15,width),torch.nn.Tanh(),
                              torch.nn.Linear(width,y.shape[1]))
    opt = torch.optim.Adam(net.parameters(),lr=.005)
    losses = []
    for _ in range(400):
        loss = (net(f)-tgt).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    net.requires_grad_(False).eval()
    state.update({k:v.numpy() for k,v in net.state_dict().items()})
    state['loss'] = np.array(losses)
    state['shift'] = (cy-old.decide(net,state,cx)[0]).mean(0)
    return net,state


def values(output,free_same):
    pred = output.reshape(*output.shape[:-1],2,-1).copy()
    if pred.shape[-1]==3:
        pred = pred[...,:1]+pred[...,1:]
    pred[...,0,:] = np.where(free_same[...,None],0.,pred[...,0,:])
    return pred


def choose(pred):
    fallback = (pred[...,0,:]>0).astype('int8')
    buy = pred[...,1,:]>np.maximum(pred[...,0,:],0.)
    return np.where(buy,2,fallback).astype('int8'),fallback


def old_model(key):
    path = OLD/'results'/f'train{key}.npz'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert f'{digest}  results/{path.name}' in (OLD/'SHA256SUMS').read_text().splitlines()
    with np.load(path,allow_pickle=False) as z:
        net = torch.nn.Sequential(torch.nn.Linear(14,8),torch.nn.Tanh(),torch.nn.Linear(8,2))
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in net.state_dict()})
        return net.requires_grad_(False).eval(),dict(z),digest


def decide(split,joint,baseline,x):
    same = x[...,14]==0
    raw = old.decide(*split,x)[0]
    direct = old.decide(*joint,x)[0]
    v = values(raw+split[1]['shift'],same)
    main,off = choose(v)
    cold = choose(values(raw,same))[0]
    pooled = choose(values(direct+joint[1]['shift'],same))[0]
    past,simple = old.decide(*baseline,x[...,:14])
    decision = np.stack((main,off,cold,pooled,2*(past>0),2*simple),axis=-1).astype('int8')
    return dict(raw=raw,direct=direct,past=past,decision=decision)


def coverage(data,learn):
    seen = set(map(tuple,learn['profile'].reshape(-1,4)))
    return np.array([[tuple(p) not in seen for p in world] for world in data['profile']])


def take(a,which):
    # Actions on axis 2, horizons last.
    return np.take_along_axis(a,which[:,:,None,:],axis=2)[:,:,0,:]


def effects(data):
    costs = data['totals'].mean(2)
    loss = costs[...,:3].sum(-1)
    total = -(loss[...,:1]+loss[...,1:])/DEN
    net,off,cold,joint,previous,simple = np.moveaxis(data['decision'],-1,0)
    chosen = take(total,net)
    low = take(total,off)
    delta = total[...,2,:]-low
    buy = net==2
    fraction = buy.mean(1,keepdims=True)
    perms = (buy.astype(float)-fraction)*delta
    assert np.allclose(perms,chosen-(fraction*total[...,2,:]+(1-fraction)*low),atol=1.e-14,rtol=0.)
    scalar = dict(off=chosen-low,permuted=perms,G=chosen-total[...,0,:],F=chosen-total[...,1,:],
                  P=chosen-total[...,2,:],old=chosen-take(total,previous),
                  simple=chosen-take(total,simple),cold=chosen-take(total,cold),
                  joint=chosen-take(total,joint),buy=buy,free=net==1,
                  movable=np.broadcast_to((fraction>0)&(fraction<1),buy.shape),
                  missed=(~buy)*np.maximum(0,delta),harm=buy*np.maximum(0,-delta),
                  useful=buy*np.maximum(0,delta),positive_skip=(~buy)&(delta>0),
                  negative_bought=buy&(delta<0),
                  oracle=total.max(2)-chosen)
    for k,i in [('mse',0),('spend',1),('fee',2),('requests',3)]:
        rate = (costs[...,:1,i]+costs[...,1:,i])/DEN
        scalar[k] = take(rate,net)
        scalar[k+'_vs_off'] = scalar[k]-take(rate,off)
    scalar['half_price'] = scalar['off']+.5*scalar['spend_vs_off']
    scalar['double_price'] = scalar['off']-scalar['spend_vs_off']
    pre = np.repeat(-loss[...,:1],2,axis=-1)/DEN
    scalar['probe_effect'] = take(pre,net)-take(pre,off)
    scalar['future_effect'] = scalar['off']-scalar['probe_effect']
    scalar['probe_spend'] = buy*costs[...,2,0,1,None]/DEN
    assert np.allclose(scalar['off'],scalar['useful']-scalar['harm'],atol=1e-13)
    return scalar

def summary_rows(seed,exam):
    metrics = effects(exam)
    seen = exam['unseen']
    edge = exam['edges']
    flags = {'unseen':seen,'no_buys':edge[...,0]|edge[...,2],'all_buys':edge[...,1]|edge[...,3]}
    rows = []
    for i,world in enumerate(('main',*WORLDS)):
        sl = slice(0,2) if i==0 else slice(i-1,i)
        for j,h in enumerate(('all','short','long')):
            idx = slice(None) if j==0 else slice(j-1,j)
            result = {k:float(v[sl,:,idx].mean()) for k,v in metrics.items()}
            for k,mask in flags.items():
                result[k] = float(mask[sl].mean())
                for m in ['off','buy']:
                    result[k+'_'+m] = float((metrics[m][sl,:,idx]*mask[sl,:,None]).mean())
            rows.append(dict(seed=seed,world=world,horizon=h,**result))
    return rows


def ci(z):
    assert len(z)==13 and np.all(np.isfinite(z))
    m,sd = float(np.mean(z)),float(np.std(z,ddof=1))
    w = t.ppf(.975,12)*sd/np.sqrt(13)
    p = float(2*t.sf(abs(m)*np.sqrt(13)/sd,12)) if sd else float(m==0)
    return dict(mean=m,low=float(m-w),high=float(m+w),p=p)


def holm(tests):
    fam = {k:v.copy() for k,v in tests.items()}
    last = 0.
    for i,k in enumerate(sorted(fam,key=lambda k:fam[k]['p'])):
        last = min(1.,max(last,fam[k]['p']*(len(fam)-i)))
        fam[k].update(adj=last,passed=bool(last<=.05 and fam[k]['low']>0))
    return fam


def combine(rows):
    panels = {}
    for w in ('main',*WORLDS):
        panels[w] = {}
        for h in ('all','short','long'):
            panel = [r for r in rows if (r['world'],r['horizon'])==(w,h)]
            vals = {k:ci([r[k] for r in panel]) for k in rows[0] if k not in ('seed','world','horizon')}
            panels[w][h] = vals
    main = panels['main']['all']
    sets = {'primary':('off','permuted'),'practical':('G','F','P','old','simple')}
    fam = {k:holm({n:main[n] for n in group}) for k,group in sets.items()}
    ok = {k:all(x['passed'] for x in group.values()) for k,group in fam.items()}
    covered = main['movable']['mean']>0
    primary = ok['primary'] and covered
    return dict(primary=primary,practical=primary and ok['practical'] and main['G']['mean']>=.0001,
                covered=covered,families=fam,panels=panels)


def run(folder,verify=False,smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    d10.d5.prev.setup()
    if not verify:
        folder.mkdir(exist_ok=False)
    rows = []
    for i,seed in enumerate(SEEDS):
        if smoke:
            seed += 900000
        def save(tag,values):
            d10.save_npz(folder/f'{tag}{seed}.npz',values,verify)
        core,nets,b,meta = old.load(50001+i)
        baseline,state,digest = old_model(51001+i)
        assert state['global_bias']==b
        weights = (core,nets,b)
        train_data,cal_data,exam = [histories(seed,j,2 if smoke else n,weights)
                                    for j,n in enumerate((96,48,48))]
        exam['unseen'] = coverage(exam,train_data)
        for j,dataset in enumerate([train_data,cal_data]):
            dataset.update(outcomes(dataset,1,weights))
            save(('train','cal')[j],dataset)
        split = train(seed,train_data,cal_data,False)
        joint = train(seed,train_data,cal_data,True)
        weights_dict = {label+'_'+k:v for label,model in [('split',split),('joint',joint)]
                        for k,v in model[1].items()}
        save('model',dict(seed=np.array(seed),global_bias=np.array(b),old_digest=np.array(digest),
                          **meta,**weights_dict))
        exam.update(decide(split,joint,(baseline,state),exam['x']))
        # No future sample has been generated at this point.
        save('lock',exam)
        exam.update(outcomes(exam,3,weights))
        save('probes',{k:exam.pop(k) for k in ('probe_score','probe_delta')})
        save('line',exam)
        rows.extend(summary_rows(seed,exam))
        print(seed,'verified' if verify else 'complete',flush=True)
    stats = combine(rows)
    versions = dict(python=platform.python_version(),machine=platform.machine(),
                    torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,
                    threads=torch.get_num_threads(),worlds=WORLDS,actions=['G','F','P'],
                    policies=NAMES,horizons=old.HORIZONS.tolist(),tariffs=d10.T.tolist(),smoke=smoke)
    for name,obj in [('summary',stats),('versions',versions)]:
        d10.d9.save(folder/(name+'.json'),json.dumps(obj,indent=2,allow_nan=False)+'\n',verify)
    d10.table(folder/'lines.csv',rows,verify)
    print({k:v for k,v in stats.items() if k!='panels'})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run(args.destination,args.verify,args.smoke)

