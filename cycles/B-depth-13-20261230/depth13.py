"""B-depth-13. Frozen archive selector and learned use of a potentially corrupted log."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
import torch

OLD = Path(__file__).resolve().parents[1]/'B-depth-12-20261229'
if not OLD.exists():
    OLD = OLD.parent/'depth12'
sys.path.insert(0,str(OLD))
import depth12 as prev

engine = prev.old
SEEDS = tuple(range(53001,53014))
DEN = prev.DEN
WORLDS = ('base','held')
CHANNELS = ('clean','shuffled','partial')
FAMILIES = {'archive':('G','F','count','permuted'),
            'probes':('quality','off','matched'),
            'practical':('G','P','rule','old')}


def models(index):
    source = OLD/'results'/f'model{52001+index}.npz'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert f'{digest}  results/{source.name}' in (OLD/'SHA256SUMS').read_text().splitlines()
    core,controller,b,meta = engine.load(50001+index)
    with np.load(source,allow_pickle=False) as z:
        assert b == z['global_bias']
        for k,v in meta.items():
            np.testing.assert_array_equal(v,z[k])
        state = {k[6:]:z[k] for k in z.files if k.startswith('split_')}
    net = torch.nn.Sequential(torch.nn.Linear(15,8),torch.nn.Tanh(),torch.nn.Linear(8,6))
    net.load_state_dict({k:torch.from_numpy(state[k]) for k in net.state_dict()})
    return (core,controller,b),(net.requires_grad_(False).eval(),state),dict(
        **meta,selector_digest=np.array(digest),global_bias=np.array(b))


def channels(delta,mask,source,key,partial):
    """Permute observed rewards only, independently of the values being reordered."""
    out = [np.where(mask,delta,0.)]
    for i in range(1,3 if partial else 2):
        rng = np.random.default_rng([int(source),13,key+(10 if i==2 else 0)])
        trial = out[0].copy()
        for row,valid in zip(trial,mask):
            ids = np.flatnonzero(valid)
            if i==2:
                ids = rng.permutation(ids)[:len(ids)//2]
            row[ids] = row[rng.permutation(ids)]
        out.append(trial)
    return np.stack(out,axis=1)


def indicator(score,delta,b,source,partial):
    mask = score>b
    values = channels(delta,mask,source,0,partial)
    n = mask.sum(1).clip(min=1)
    x = np.where(mask,score-(score*mask).sum(1,keepdims=True)/n[:,None],0.)
    y = np.where(mask[:,None],values-values.sum(2,keepdims=True)/n[:,None,None],0.)
    norm = np.sqrt((x*x).sum(1)[:,None]*(y*y).sum(2))
    def constant(v):
        return np.max(v,axis=-1,where=mask,initial=-np.inf)<=np.min(v,axis=-1,where=mask,initial=np.inf)
    missing = (norm==0)|(n[:,None]<2)|constant(score)[:,None]|constant(delta)[:,None]
    corr = np.divide((x[:,None]*y).sum(2),norm,out=np.zeros_like(norm),where=~missing)
    assert np.isfinite(corr).all() and (abs(corr)<1.0000001).all()
    return np.stack((corr,missing),axis=-1)


def prepare(seed,part,n,weights,selector):
    b = weights[-1]
    result = []
    for i,w in enumerate(WORLDS):
        source = seed*1000+100*part+10*i
        row = prev.prefix(source,w,n,weights)
        score = row['recent_score'].astype(float)
        delta = row['recent_paid_delta']
        signal = indicator(score,delta,b,source,part==2)
        alt = indicator(score,np.where(score>b,delta,np.nan),b,source,part==2)
        np.testing.assert_array_equal(signal,alt)
        result.append(dict(**row,signal=signal))
    data = prev.stacked(result)
    raw = engine.decide(*selector,data['x'])[0]
    val = prev.values(raw+selector[1]['shift'],data['free']==b)
    old,a = prev.choose(val)
    assert not np.any(a & (data['free']==b)[...,None])
    return dict(**data,a=a,old=old,archive_raw=raw)


def costs(block,bias,probe):
    use = block['score'][:,None,:]>bias[...,None]
    if probe:
        use[:,2:] = True
    def sums(length):
        chosen = use[...,:length]
        count = chosen.sum(2)
        loss = block['e0'][:,:length].sum(1)[:,None]-(chosen*block['error_saved'][:,None,:length]).sum(2)
        spend = (chosen*block['cost'][:,None,:length]).sum(2)
        return np.stack((loss,spend,prev.FEE*count,count),axis=-1)
    if probe:
        out = sums(128)
        assert np.all(out[:,2:,3]==128) and np.all(out[:,2:]==out[:,2:3])
        return out[:,:,None,:]
    return np.stack((sums(128),sums(4096)),axis=2)


def realize(source,w,r,free,weights,partial):
    n = len(free)
    first = engine.block(source+2+2*r,w,n,128,*weights)
    later = engine.block(source+3+2*r,w,n,4096,*weights)
    score,delta = first['score'],first['delta']
    copies = channels(delta,np.ones_like(delta,bool),source,r+1,partial)
    np.testing.assert_array_equal(np.sort(copies),np.sort(copies[:,0:1]).repeat(copies.shape[1],1))
    paid = np.column_stack([engine.refit(score,arm) for arm in copies.transpose(1,0,2)])
    bias = np.column_stack((np.full(n,weights[-1]),free,paid))
    return dict(totals=np.concatenate((costs(first,bias,True),costs(later,bias,False)),axis=2),
                paid=paid,digest=engine.d5.digest(*first.values(),*later.values()))


def outcomes(data,copies,weights):
    result = []
    for i,w in enumerate(WORLDS):
        rows = [realize(int(data['source'][i]),w,r,data['free'][i],weights,copies>1) for r in range(copies)]
        result.append({k:np.stack([r[k] for r in rows],axis=int(rows[0][k].ndim>0)) for k in rows[0]})
    return prev.stacked(result)


def unpack(totals):
    # Worlds, histories, action (G, F, then P by channel), horizon, cost component.
    mean = totals.mean(2)
    parts = (mean[...,:1,:]+mean[...,1:,:])/DEN[:,None]
    return -parts[...,:3].sum(-1),parts


def select(values,action):
    assert np.isin(action,(0,1)).all()
    return np.where(action==1,values[:,:,1],values[:,:,0])


def features(data,signal=None):
    if signal is None:
        signal = data['signal']
    shared = np.concatenate((data['x'],data['a']),axis=-1)
    return np.concatenate((np.repeat(shared[:,:,None],signal.shape[2],axis=2),signal),axis=-1)


def raw(net,state,x):
    return net(torch.Tensor((x-state['x_mean'])/state['x_std'])).numpy()*state['y_std']+state['y_mean']


def train(seed,training,calibration):
    def xy(data):
        value,_ = unpack(data['totals'])
        target = value[:,:,2:]-select(value,data['a'])[:,:,None]
        return features(data).reshape(-1,19),target.reshape(-1,2)
    x,y = xy(training)
    cx,cy = xy(calibration)
    state = {}
    def standardized(v,name):
        m,s = v.mean(0),v.std(0).clip(min=1e-10)
        state[name+'_mean'],state[name+'_std'] = m,s
        return torch.Tensor((v-m)/s)
    f,t = standardized(x,'x'),standardized(y,'y')
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(19,8),torch.nn.Tanh(),torch.nn.Linear(8,2))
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
    state['shift'] = (cy-raw(net,state,cx)).mean(0)
    return net,state


def policy(net,state,exam):
    def forecast(signal):
        return raw(net,state,features(exam,signal))+state['shift']
    signal = exam['signal']
    value = forecast(signal)
    assert np.isfinite(value).all()
    shared = forecast(np.repeat(signal[:,:,:1],3,axis=2))
    np.testing.assert_array_equal(shared>0,np.repeat(value[:,:,:1]>0,3,axis=2))
    swap = forecast(signal[:,:,[1,0,2]])
    np.testing.assert_array_equal(swap>0,(value>0)[:,:,[1,0,2]])
    def encoding(synthetic):
        choices = []
        for code in (-1.,0.,1.):
            test = signal.copy()
            if synthetic:
                test[...,1] = 1.
            test[...,0] = np.where(test[...,1],code,test[...,0])
            choices.append(forecast(test)>0)
        return np.stack(choices,axis=-1)
    actual = encoding(False)
    np.testing.assert_array_equal(actual[...,1],value>0)
    return dict(predicted=value,buy=value>0,natural=actual,artificial=encoding(True))


def permutation(a,eligible):
    count = eligible.sum(1,keepdims=True)[...,None]
    return np.where(eligible[...,None],a.sum(1,keepdims=True)/count.clip(min=1),0.)


def metrics(data,b,totals):
    # All effects are averages over copies before sign classification.
    v,parts = unpack(totals)
    a = data['a']
    buy = data['buy']
    x = data['x']
    ga = select(v,a)
    free = data['free']>b
    assert np.all(a<=free[...,None])
    gap = v[:,:,1]-v[:,:,0]
    rho = permutation(a,free)
    counter = np.abs(x[...,2]-x[...,9])>=.10
    pa = dict(G=ga-v[:,:,0],F=ga-v[:,:,1],count=(a-counter[...,None])*gap,
              permuted=(a-rho)*gap,eligible=np.repeat(free[...,None],2,axis=-1),choose=a,
              movable=(rho>0)&(rho<1),good=(a==1)&(gap>0),bad=(a==1)&(gap<0),
              missed=(a==0)&(gap>0))
    p = v[:,:,2:]
    gain = p-ga[:,:,None]
    flags = buy[:,:,:2]
    pooled = flags.mean(2,keepdims=True)
    matches = (flags-pooled)*gain[:,:,:2]
    pb = dict(quality=p[:,:,0]-p[:,:,1],off=(buy*gain)[:,:,:2].mean(2),
              matched=matches.mean(2),changed=flags[:,:,0]!=flags[:,:,1],
              swapped=((flags-flags[:,:,::-1].astype(float))*gain[:,:,:2]).mean(2),
              shared=((flags-flags[:,:,:1].astype(float))*gain[:,:,:2]).mean(2))
    np.testing.assert_allclose(pb['swapped'],2*pb['matched'],atol=1e-14)
    simple = (data['signal'][...,0,None]>0)&np.array([False,True])
    old = data['old']==2
    pp = dict(G=pb['off']+pa['G'],P=((flags-1.)*gain[:,:,:2]).mean(2),
              rule=((flags-simple[:,:,:2].astype(float))*gain[:,:,:2]).mean(2),
              old=((flags-old[:,:,None].astype(float))*gain[:,:,:2]).mean(2))
    for label,values in [('archive',pa),('probes',pb),('practical',pp)]:
        for name,val in values.items():
            assert val.shape==a.shape and np.isfinite(val).all(),(label,name)
    def contribution(z):
        value = -z.sum(-1)/DEN
        return value[:,:,2:]-select(value,a)[:,:,None]
    first = contribution(totals.mean(2)[...,0:1,:3])
    rest = contribution(totals.mean(2)[...,1:,:3])
    np.testing.assert_allclose(gain,first+rest,rtol=0.,atol=1.e-12)
    absent = np.repeat(data['signal'][...,1,None]>0,2,axis=-1)
    def changed(key):
        z = data[key]
        return (z[...,0]!=z[...,1])|(z[...,2]!=z[...,1])
    situation = dict(buy=buy,off=buy*gain,always=gain,good=buy&(gain>0),bad=buy&(gain<0),
                     missed=~buy&(gain>0),zero=buy&(gain==0),before=buy*first,
                     after=buy*rest,missing=absent,recoded=changed('natural'),
                     synthetic=changed('artificial'),gain_kept=np.where(buy,gain.clip(min=0),0),
                     harm=np.where(buy,(-gain).clip(min=0),0))
    for k,j in [('mse',0),('spend',1),('fee',2),('paid',3)]:
        fallback = select(parts[...,j],a)[:,:,None]
        situation[k] = np.where(buy,parts[:,:,2:,:,j],fallback)
        situation[k+'_delta'] = situation[k]-fallback
    np.testing.assert_allclose(situation['off'],-sum(situation[k+'_delta'] for k in ('mse','spend','fee')),
                               rtol=0.,atol=1.e-12)
    return dict(archive=pa,probes=pb,practical=pp),situation


def rows(seed,panels,channels):
    tests,diagnostics = [],[]
    for i,w in enumerate(WORLDS):
        for j,h in enumerate(engine.HORIZONS):
            names = dict(seed=seed,world=w,horizon=int(h))
            tests.append(dict(**names,**{kind+'_'+key:float(v[i,:,j].mean())
                                         for kind,row in panels.items() for key,v in row.items()}))
            for k,ch in enumerate(CHANNELS):
                diagnostics.append(dict(**names,channel=ch,
                                        **{key:float(v[i,:,k,j].mean()) for key,v in channels.items()}))
    return tests,diagnostics


def interval(z):
    return dict(**prev.ci(z),positive=int((np.asarray(z)>0).sum()),paired=list(map(float,z)))


def summarize(tests,info):
    def group(records,skip):
        return {key:interval([np.mean([row[key] for row in records[4*i:4*i+4]]) for i in range(13)])
                for key in list(records[0])[skip:]}
    all_tests = group(tests,3)
    summaries = {ch:group([row for row in info if row['channel']==ch],4) for ch in CHANNELS}
    families = {label:prev.holm({k:all_tests[label+'_'+k] for k in names})
                for label,names in FAMILIES.items()}
    checks = {label:all(r['passed'] for r in group.values()) for label,group in families.items()}
    archive = checks['archive'] and all_tests['archive_movable']['mean']>0
    probes = checks['probes'] and all_tests['probes_changed']['mean']>0
    primary = archive and probes
    return dict(primary=primary,archive=archive,probes=probes,replicated=families['archive']['G']['passed'],
                practical=primary and checks['practical'] and families['practical']['G']['mean']>=.0001,
                families=families,all_tests=all_tests,channels=summaries)


def run(folder,verify=False,smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    engine.d5.prev.setup()
    if not verify:
        folder.mkdir(exist_ok=False)
    tests,info = [],[]
    for i,seed in enumerate(SEEDS):
        if smoke:
            seed += 900000
        def save(tag,values):
            prev.d10.save_npz(folder/f'{tag}{seed}.npz',values,verify)
        w,selector,meta = models(i)
        train_set,cal,exam = [prepare(seed,j,3 if smoke else n,w,selector)
                              for j,n in enumerate((64,32,64))]
        for panel in [train_set,cal]:
            panel.update(outcomes(panel,1,w))
        net,state = train(seed,train_set,cal)
        exam.update(policy(net,state,exam))
        lock = dict(seed=np.array(seed),**meta,**exam)
        for tag,d in [('model',state),('archive',selector[1]),('train',train_set),('cal',cal)]:
            lock.update({tag+'_'+key:v for key,v in d.items()})
        # The complete decision lock is on disk before even constructing the exam future.
        save('lock',lock)
        result = outcomes(exam,3,w)
        save('line',result)
        line,extra = rows(seed,*metrics(exam,w[-1],result['totals']))
        tests.extend(line)
        info.extend(extra)
        print(seed,'verified' if verify else 'complete',flush=True)
    summary = summarize(tests,info)
    versions = dict(python=platform.python_version(),machine=platform.machine(),
                    torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,
                    threads=torch.get_num_threads(),worlds=WORLDS,channels=CHANNELS,
                    actions=['G','F','Pclean','Pshuffled','Ppartial'],smoke=smoke,
                    horizons=engine.HORIZONS.tolist(),tariffs=prev.d10.T.tolist())
    for name,obj in [('summary',summary),('versions',versions)]:
        prev.d10.d9.save(folder/(name+'.json'),json.dumps(obj,indent=2,allow_nan=False)+'\n',verify)
    prev.d10.table(folder/'lines.csv',tests,verify)
    prev.d10.table(folder/'channels.csv',info,verify)
    print({k:v for k,v in summary.items() if isinstance(v,bool)})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run(args.destination,args.verify,args.smoke)

