"""Read Life-H17 records as an independent evaluator. No simulator imports."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats

EQ = np.testing.assert_array_equal


def near(a,b,key):
    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-10,equal_nan=False,err_msg=key)


def compare(expected,found,key='summary'):
    if isinstance(expected,dict):
        assert isinstance(found,dict) and expected.keys()==found.keys(),key
        return sum(compare(v,found[k],key+'.'+k) for k,v in expected.items())
    if isinstance(expected,list):
        assert isinstance(found,list) and len(expected)==len(found),key
        return sum(compare(v,found[i],key+'.'+str(i)) for i,v in enumerate(expected))
    if type(expected) in (bool,int,str,type(None)):
        assert type(found) is type(expected) and found==expected,key
    else:
        assert type(found) is float,key
        near(expected,found,key)
    return 1


def read(path):
    with np.load(path,allow_pickle=False) as archive:
        d = dict(archive)
        if len(archive.files)!=len(d) or not all(np.isfinite(a).all() for a in d.values()):
            raise ValueError('Invalid archive')
    return d


MODES = ('full','reset','blank','shuffle','frozen','lag','direct','fixed','allT')


def basis(x,h):
    return np.concatenate([np.ones((*x.shape[:-1],1)),x,np.tanh(x @ h)],axis=-1)


def refit(train,saved):
    def fit(inputs,choices,targets,n,seed):
        p = inputs.shape[-1]
        h = np.random.default_rng(seed).standard_normal((p,32))*(1/np.sqrt(p))
        a = basis(inputs,h)
        ridge = (2*np.eye(p+33))[1:]
        weights = []
        for j in range(n):
            sel = choices==j
            assert np.any(sel)
            m = np.vstack((a[sel],ridge))
            rhs = np.r_[targets[sel],np.zeros(len(ridge))]
            w,_,rank,_ = np.linalg.lstsq(m,rhs,rcond=None)
            assert rank==a.shape[-1]
            weights.append(w)
        return h,np.stack(weights,axis=-1)
    x,events = train['features'],train['events']
    h,w = fit(x,events[...,2],events[...,7],3,179001)
    selected = events[:,:4,4]
    next_score = events[:,1:,7]-.000004*selected
    inp = np.concatenate([x[:,:4],train['payload'][:,:4]],axis=2)
    g,v = fit(inp,selected,next_score,2,179002)
    params = dict(h=h,w=w,g=g,v=v)
    assert params.keys()==saved.keys()
    worst = max(np.abs(value-saved[k]).max() for k,value in params.items())
    for k,value in params.items():
        near(value,saved[k],k)
    print('5 readouts fit independently by augmented least squares, max error',worst)
    return params


def validate_world(d,part):
    size = 128 if part=='train' else 32
    base = dict(train=171001,test=171101,confirm=171201)[part]
    ids = [(s,i) for s in range(base,base+4) for i in range(size)]
    EQ(d['seeds'],ids)
    schedule = []
    for s,i in ids:
        rng = np.random.default_rng([s,i,0,1])
        law = [int(rng.integers(2))]
        gap = [0]
        for a,b in rng.permutation([(1,0),(1,1),(4,0),(4,1)]):
            gap.append(a)
            law.append((law[-1]+b)%2)
        schedule.append([law,gap])
    EQ(d['law'],np.array(schedule)[:,0])
    EQ(d['gap'],np.array(schedule)[:,1])
    assert all(d[k].dtype==np.int64 for k in ('seeds','gap','law'))


def logs(d,signals,part):
    training = part=='train'
    event = d['events'][:,None] if training else d['log']
    assert event.shape==((512,1,5,14) if training else (128,9,5,16))
    states = {}
    for key,width in [('features',15),('payload',7),('trial',5),('writes',2)]:
        if training and key=='writes':
            continue
        x = signals[key][:,None] if training else signals[key]
        assert x.shape==event.shape[:3]+(width,)
        states[key] = x
    pay = 9 if training else 11
    n,end,arm,action,write,key,answer,reward,used = np.moveaxis(event[...,:9],-1,0)
    cost,steps,trial_fee,delay,memory = np.moveaxis(event[...,pay:],-1,0)
    for x in (end,n):
        assert np.isin(x,[3,6,9,12]).all()
    EQ(n[:,:,0],np.broadcast_to(3+3*(d['seeds'][:,1:2]%2),n[:,:,0].shape))
    EQ(n[:,:,1:],end[:,:,:-1])
    EQ(end,n+action*3)
    assert np.isin(arm,[0,1,2]).all() and np.isin(action,[0,1]).all()
    assert np.isin(write,[0,1]).all() and (write[:,:,4]==0).all()
    assert (arm[n==12]==0).all() and (steps>0).all()
    x,trial = states['features'],states['trial']
    EQ(12*x[...,0],n)
    assert (x[...,:5]>=0).all() and (x[...,3]<=1).all()
    active = arm==2
    assert (trial>=0).all() and (trial[~active]==0).all()
    _,fc,fo,gc,go = np.moveaxis(trial,-1,0)
    EQ(action,np.where(active,.8*(fc-gc)+.2*(fo-go)>0,arm))
    content = np.stack([arm==0,arm==1,arm==2,action,50*reward,100*(fc-gc),100*(fo-go)],axis=-1)
    near(content,states['payload'],'memory payload')
    EQ(memory,4000*(key>=0)+8000*write)
    reserve = np.full((1,event.shape[1],1),12000,dtype=np.int64)
    if not training:
        reserve[:,[2,7]] = 0
    u,v = n*(6+n),(n+3)*(9+n)
    EQ(delay,1200*u*d['gap'][:,None])
    EQ(trial_fee,(1600*u+1360*v)*active)
    one = 1200*end*(end+6)
    EQ(steps,(810000-reserve-trial_fee)//one)
    EQ(cost,120000+delay+memory+steps*one+trial_fee)
    assert (cost<=930000+delay).all()
    if training:
        EQ(used,np.zeros_like(used))
    else:
        expected = reward.copy()
        expected[:,[4,7]] = 0
        expected[:,5,0] = 0
        expected[:,5,1:] = reward[:,5,:4]
        EQ(used,expected)
    return event,states


def verify_choices(d,event,state,params):
    training = params is None
    nlines,modes = event.shape[:2]
    x,payload = state['features'],state['payload']
    keys = np.full(event.shape[:3],-1)
    values = np.full_like(keys,-1)
    memory = np.zeros_like(x[...,5:])
    for i,mode in np.ndindex(nlines,modes):
        write = event[i,mode,:,4]
        for t in range(1,5):
            idx = np.flatnonzero(write[:t])
            if not len(idx):
                continue
            current = x[i,mode,t,:5]
            distances = np.linalg.norm(x[i,mode,idx,:5]-current,axis=1)
            p = distances.argmin()
            key = idx[p]
            val = idx[(p+(mode==3))%len(idx)]
            keys[i,mode,t],values[i,mode,t] = key,val
            memory[i,mode,t] = [1,(t-key)/4,distances[p],*payload[i,mode,val]]
    EQ(event[...,5],keys)
    EQ(event[...,6],values)
    near(memory,x[...,5:],'key, lag, distance, content')
    if training:
        for i,(seed,line) in enumerate(d['seeds']):
            for t,rec in enumerate(event[i,0]):
                route = 0 if rec[0]==12 else 2 if t==0 else np.random.default_rng(
                         [seed,line,t,80]).integers(3)
                save = np.random.default_rng([seed,line,t,81]).integers(2) if t<4 else 0
                assert rec[2]==route and rec[4]==save
        print('2560 training decisions, writes and tariffs checked')
        return
    h,w,g,v = (params[k] for k in ('h','w','g','v'))
    z = basis(x,h)
    prior = z @ w
    near(prior,d['prior'],'prior')
    write_pred = basis(np.concatenate([x,payload],axis=-1),g) @ v
    write_pred[:,[2,7]] = 0
    write_pred[:,:,4] = 0
    near(write_pred,state['writes'],'write scores')
    EQ(write_pred.argmax(-1),event[...,4])
    # Reconstruct the prediction as a Gram-matrix sum over earlier updates
    # to the same arm. No controller object or mutable output weights.
    scored = prior.copy()
    for prev in range(4):
        feat = z[:,:,prev]
        responses = event[:,:,prev,8]
        arms = event[:,:,prev,2].astype(int)
        pred = np.take_along_axis(scored[:,:,prev],arms[...,None],axis=-1)[...,0]
        rate = .35*(responses-pred)/(feat*feat).sum(-1)
        rate[:,[4,7]] = 0
        gram = (feat[:,:,None]*z[:,:,prev+1:]).sum(-1)
        scored[:,:,prev+1:] += (gram*rate[...,None])[...,None]*np.eye(3)[arms][:,:,None]
    near(scored,d['scores'],'adapted scores')
    route = scored.argmax(-1)
    route[:,:,0] = 2
    route[:,6] = scored[:,6,:,:2].argmax(-1)
    route[:,7] = 0
    route[:,8] = 2
    route[event[...,0]==12] = 0
    EQ(route,event[...,2])
    print('5760 linked choices, retrievals, updates, writes and charges checked')


def panel(d):
    records,log = d['first'],d['log']
    assert records.shape==(128,3,2,4,4) and (records>=0).all()
    n = log[:,0,0,0]
    for i in range(3):
        for act in (0,1):
            m = n+3*act
            unit = 1200*m*(6+m)
            f = records[:,i,act]
            extra = np.zeros((128,4))
            extra[:,0] = 12000+(i>0)*(1600*n*(n+6)+1360*(n+3)*(n+9))
            EQ(f[...,3],(810000-extra)//unit[:,None])
            EQ(f[...,2],120000+f[...,3]*unit[:,None]+extra)
    # First generation of each trajectory uses the same streams as the panel.
    for i,j in [(0,6),(1,1),(2,0)]:
        row = log[:,j,0]
        cell = records[np.arange(128),i,row[:,3].astype(int),0]
        EQ(cell[:,:2],row[:,9:11])
        EQ(cell[:,2],row[:,11]-row[:,15]+12000)
        EQ(cell[:,3],row[:,12])
    return np.stack([r[:,int(e[0,0,3])] for r,e in zip(records,log,strict=True)])


def family(diffs):
    table = {}
    for key,v in diffs.items():
        assert v.shape==(128,) and np.isfinite(v).all()
        mean = v.mean()
        if np.unique(v).size==1:
            low,high,p = mean,mean,float(mean==0)
        else:
            t = stats.ttest_1samp(v,popmean=0.)
            low,high = t.confidence_interval(.95)
            p = t.pvalue
        table[key] = dict(mean=mean,low=low,high=high,p=p,
                          series=[part.mean() for part in np.split(v,4)],
                          positive=int(np.count_nonzero(v>0)))
    raw = np.array([s['p'] for s in table.values()])
    ids = np.argsort(raw)
    adjusted = np.maximum.accumulate(raw[ids]*np.arange(len(ids),0,-1)).clip(max=1)
    for result,p in zip(table.values(),adjusted[np.argsort(ids)],strict=True):
        result.update(holm=p,passed=bool(p<=.05 and result['low']>0 and
                                         np.count_nonzero(np.array(result['series'])>0)>=3))
    return table


def summarize(d):
    log = d['log']
    x,frozen = log[:,0,1:],log[:,4,1:]
    eligible = x[:,:,0]!=12
    free = x[eligible]
    count = lambda mask:int(np.count_nonzero(mask))
    changed = (frozen[...,0]!=12)&(frozen[...,2]!=x[...,2])&eligible
    n,m = len(free),count(free[:,2]==2)
    g = count(free[:,3])
    written = count(log[:,0,:,4])
    read = count(log[:,0,:,5]!=-1)
    altered = count(log[:,3,:,5]-log[:,3,:,6])
    counts = dict(probe=m,direct=n-m,growth=g,hold=n-g,write=written,skip=512-written,
                  read=read,altered=altered,changed=count(changed))
    storage = 24<=written<=488 and read>=24 and altered>=12
    coverage = storage and 24<=m<=n-24 and 12<=g<=n-12
    scores = {}
    memory = {}
    for i,name in enumerate(MODES):
        rec = log[:,i]
        scores[name] = (.8*rec[:,:,9]+.2*rec[:,:,10]+5.e-10*rec[:,:,11]).mean(axis=1)
        memory[name] = rec[:,3:,10].mean()
    safe = bool(memory['full']<=1.05*memory['fixed'])
    main = {k:scores[k]-scores['full'] for k in ('reset','blank','shuffle','frozen','lag')}
    controls = family({k:scores[k]-scores['full'] for k in ('direct','fixed','allT')})
    matched = panel(d)
    old = matched[:,:,2:,1].mean(axis=(0,2))
    cost = (.8*matched[...,0]+.2*matched[...,1]+5.e-10*matched[...,2]).mean(axis=2)
    specific = family(dict(main,carry=cost[:,1]-cost[:,2]))
    main_results = family(main)
    primary = coverage and all(r['passed'] for r in main_results.values())
    practical = primary and safe and all(r['passed'] for r in controls.values())
    passed = {k for k,r in specific.items() if r['passed']}
    flags = dict(carry=bool('carry' in passed and old[2]<=1.05*old[1]),
                 memory=storage and {'blank','shuffle'}<=passed,
                 online=counts['changed']>=12 and {'lag','frozen'}<=passed)
    return dict(primary=primary,practical=practical,coverage=coverage,counts=counts,
                retention=safe,eligible=flags,main=main_results,controls=controls,specific=specific,
                mean_loss={k:v.mean() for k,v in scores.items()},old=memory,
                paired_loss=cost.mean(axis=0).tolist(),paired_old=old.tolist())


def audit(root):
    root = Path(root)
    train = read(root/'train.npz')
    assert set(train)=={'seeds','law','gap','features','payload','trial','events'}
    validate_world(train,'train')
    verify_choices(train,*logs(train,train,'train'),None)
    fitted = refit(train,read(root/'models.npz'))
    reports = []
    for part,file in [('test','summary'),('confirm','confirmation')]:
        d = read(root/(part+'.npz'))
        signals = read(root/(part+'-signals.npz'))
        assert set(d)=={'seeds','law','gap','log','prior','scores','first'}
        assert set(signals)=={'features','payload','trial','writes'}
        assert (d['log'][...,9:11]>=0).all()
        assert d['prior'].shape==d['scores'].shape==(128,9,5,3)
        validate_world(d,part)
        verify_choices(d,*logs(d,signals,part),fitted)
        fields = summarize(d)
        n = compare(fields,json.loads((root/(file+'.json')).read_text()))
        print(part,n,'summary fields checked including three Holm families')
        reports.append(fields)
    gates = {key:all(r['eligible'][key] for r in reports) for key in ('carry','memory','online')}
    gates['autonomous'] = all(gates.values()) and all(r['practical'] for r in reports)
    compare(gates,json.loads((root/'eligibility.json').read_text()))
    print('PASS. Eligibility',gates)
    return gates


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B audit17.py LIFE_RESULTS')
    audit(sys.argv[1])
