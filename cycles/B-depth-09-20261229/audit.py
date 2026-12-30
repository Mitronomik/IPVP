"""NumPy-only verification of the full held-out archive, with no training imports."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


T = np.array([.005,.030,.080])
ARMS = ('split','teacher','direct','rule','force_first','force_second',
        'O','blind','joint','flat','weighted','full','force_C','force_I',
        'joint_pay','joint_offer')
W = {'teacher':24,'weighted':4,'full':4,'direct':4,'flat':4,'rule':0,'O':0,'split':4,'joint':4}
SEEDS = range(49001,49014)
PANELS = dict(base=(11,2048,[0,1,3,7]),new=(12,2048,[0,2,4,6]),held=(13,4096,[2,4,5,6]))


def equal(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-11,rtol=0)


def source(v,key,digest):
    root = Path(__file__).resolve().parents[1]
    sub = root/f'B-depth-0{v}-20261229'
    if not sub.exists():
        sub = root/('depth' if v==1 else f'depth{v}')
    name = sub/'results'/f'line{key}.npz'
    assert hashlib.sha256(name.read_bytes()).hexdigest()==digest
    with np.load(name,allow_pickle=False) as z:
        return {k:z[k] for k in z if k.endswith(('weight','bias','params'))}


def original_draw(seed,panel):
    stage,n,support = PANELS[panel] if isinstance(panel,str) else (panel,65536,[0,1,3,7])
    r = np.random.default_rng([seed,stage])
    counts = r.choice(support,(n,4),p=[.30,.30,.25,.15])
    y = r.integers(2,size=n,dtype=np.int8)
    links = 2*r.integers(2,size=(n,3),dtype=np.int8)-1
    polarities = np.cumprod(np.column_stack((2*y-1,links)),axis=1)
    sums = (2*r.binomial(counts,.8)-counts)*polarities
    x = np.column_stack((counts,sums,links))
    offered = r.choice([1,3],size=n)
    fresh = np.where(r.random((n,3)) < .80,1,-1)*(2*y[:,None]-1)
    return x,y,offered,fresh


def forecasts(core,x,k,fresh):
    cell,head = core['core.cell.weight'].astype(float),core['core.head.weight'].astype(float)
    def both(local):
        h0 = local[:,0,None]/3*cell[:,0]
        msg = np.tanh(local[:,1,None]/3*cell[:,0])*x[:,8,None]
        h1 = h0+msg@cell[:,1:].T
        return [1/(1+np.exp(-(np.tanh(v)@head.T))) for v in (h0,h1)]
    raw = x[:,4:8].copy()
    augmented = raw.copy()
    augmented[:,0] += np.sum(fresh*(np.arange(3) < k[:,None]),axis=1)
    return np.column_stack((*both(raw),*both(augmented)))


def validate_weights(seed,stage,name,z,teacher,core,r):
    # Reconstruct the teacher targets for the assigned random actions independently.
    x,y,k,fresh = original_draw(seed,stage)
    a = z[name+'_action']
    p = forecasts(core,x,k,fresh)
    features = np.column_stack((abs(x[:,:8])/7, 2*abs(p[:,0]-.5), k/3, r.uniform(size=len(x))))
    if stage==1:
        q = p[np.arange(len(x)),a]
        features = np.column_stack((features,a==2,2*abs(q-.5),abs(q-p[:,0])))
    w,b,v,c = [teacher[name+'_'+k] for k in ('0.weight','0.bias','2.weight','2.bias')]
    output = np.tanh(features@w.T+b)@v.T+c
    values = abs(output[:,0] if stage==1 else output[np.arange(len(x)),a-1])

    targets = {name:values}
    arms = ['weighted','flat','full','direct']
    if stage==2:
        arms += ['split','joint']
        targets['joint_first'] = abs(output)
        targets['split_first'] = abs(np.column_stack((output.max(1),output[:,0]-output[:,1])))
    for label,v in targets.items():
        active = (v>0)&(v<=.03)
        uncertain = (v<=2.e-6)|(abs(v-.03)<2.e-6)
        count = int(z[label+'_in_band'])
        assert count>0 and abs(count-active.sum())<=uncertain.sum()
        delta = abs(float(z[label+'_flat_weight'])*count-v[active].sum())
        assert delta <= 2.e-6*count+.030002*uncertain.sum()
    for arm in arms:
        curve = z[arm+'_'+name+'_loss']
        assert curve.shape==(1800,) and np.all(np.isfinite(curve)) and np.all(curve>=0)


def validate_decisions(x,p,k,a,proposal,alt,forced,z,mentor):
    n = len(x)
    idx = np.arange(n)
    equal(mentor['params'],z['params'])
    near = 0
    for j,(b,c1,c3,b1,b3) in enumerate(z['params']):
        compute = abs(x[:,5]) >= np.where(k==1,c1,c3)
        act = np.where(compute,1,2)
        pay2 = abs(p[idx,act]-.5) <= np.where(compute,b1,b3)
        equal(a[:,j,3],np.where(abs(p[:,0]-.5)>b,0,np.where(pay2,3,act)))

    a0,a1 = a[:,:,0]>0,a[:,:,8]>0
    selected = np.where(proposal==1,forced[:,:,0],forced[:,:,1])
    other = np.where(alt==1,forced[:,:,0],forced[:,:,1])
    for i,expected in [(0,a0*selected),(4,selected),(5,3*a0),(8,a1*other),
                       (12,a0*forced[:,:,0]),(13,a0*forced[:,:,1]),(14,a1*selected),(15,a0*other)]:
        equal(a[:,:,i],expected)
    for arm in ('split','joint','weighted','teacher','full','direct','flat'):
        data = mentor if arm=='teacher' else z
        prefix = '' if arm=='teacher' else arm+'_'
        def net(stage,inputs):
            tag = prefix+stage+'_'
            w,b,v,c = [data[tag+k] for k in ('0.weight','0.bias','2.weight','2.bias')]
            return np.tanh(inputs@w.T+b)@v.T+c
        for j,t in enumerate(T):
            f = np.column_stack((abs(x[:,:8])/7, 2*abs(p[:,0]-.5), k/3, np.full(n,t*10))).astype('float32')
            values = net('first',f)
            if arm=='split':
                willingness,preference = values.T
            else:
                willingness = values.max(1)
                preference = values[:,0]-values[:,1]
            first = np.where(preference>=0,1,2)
            observed = a[:,j,ARMS.index(arm)]
            wrong = (observed>0)!=(willingness>0)
            assert np.all(abs(willingness[wrong])<2e-6)
            near += int(wrong.sum())
            if arm in ('split','joint'):
                prop = (proposal if arm=='split' else alt)[:,j]
                wrong = first != prop
                assert np.all(abs(preference[wrong])<2e-6)
                near += int(wrong.sum())
            def second(action):
                q = p[idx,action]
                inp = np.column_stack((f,action==2,2*abs(q-.5),abs(q-p[:,0]))).astype('float32')
                return net('second',inp)[:,0]
            if arm=='split':
                for i in [0,1]:
                    gain = second(np.full(n,i+1))
                    wrong = np.where(gain>0,3,i+1)!=forced[:,j,i]
                    assert np.all(abs(gain[wrong])<2e-6)
                    near += int(wrong.sum())
            if arm not in ('split','joint'):
                gain = second(first)
                wrong = (observed>0)&(observed!=np.where(gain>0,3,first))
                assert np.all(~wrong | (abs(gain)<2e-6) | (abs(preference)<2e-6))
                near += int(wrong.sum())
    equal(a[:,:,6],0)
    equal(a[:,:,7],np.repeat(a[:,1:2,0],3,axis=1))
    return near


def validate_row(r,expected,ignored):
    assert set(r)==set(expected)-set(ignored)
    for k in r:
        equal(r[k],float(expected[k]))


def score(y,p,a,proposal,forced,policies):
    # Work in reward space first. Recover forecast quality and fee decompositions.
    n = len(y)
    paid = (a>0).astype(int)+(a==3)
    fee = T[None,:,None]*paid
    sq = (p.astype(float)-y[:,None])**2
    raw = .24-sq[np.arange(n)[:,None,None],a]-fee
    metrics = {}
    for arm,w in W.items():
        i = ARMS.index(arm)
        mac = np.where(a[:,:,i]==0,13*w,28*w)
        diff = raw[:,:,i]-raw[:,:,1]
        over = paid[:,:,i]-paid[:,:,1]
        fee_gap = T[None,:]*over
        loss = .24-raw[:,:,i]-fee[:,:,i]
        prob = p[np.arange(n)[:,None],a[:,:,i]]
        good = np.where(prob==.5,.5,(prob>.5)==y[:,None])
        d = dict(reward=raw[:,:,i].mean(),mac=mac.mean(),charged=(raw[:,:,i]-mac*.01/288).mean(),
                 mse=loss.mean(),accuracy=good.mean(),quota=paid[:,:,i].mean(),cost=fee[:,:,i].mean(),
                 higher=(over>0).mean(),lower=(over<0).mean(),excess=np.maximum(0,over).mean(),
                 missing=np.maximum(0,-over).mean(),excess_error_gain=((over>0)*(diff+fee_gap)).mean(),
                 excess_cost=np.maximum(0,fee_gap).mean(),more_gain=((over>0)*diff).mean(),
                 fewer_gain=((over<0)*diff).mean(),equal_gain=((over==0)*diff).mean())
        validate_row(d,policies[arm],('seed','panel','arm'))
        metrics[arm] = d
    r = dict(mean_paid=paid[:,:,0].mean(),agreement=(a[:,:,0]==a[:,:,1]).mean())
    for i,k in enumerate(ARMS[1:],1):
        gap = raw[:,:,0]-raw[:,:,i]
        r['vs_'+k] = gap[:,[0,2]].mean() if k=='blind' else gap.mean()
    m,f,u = metrics['split'],metrics['joint'],metrics['teacher']
    rand = []
    for j,tag in enumerate(('low','mid','high')):
        r['O_'+tag] = (a[:,j,0]==0).mean()
        r['paid_'+tag] = paid[:,j,0].mean()
        r['vs_teacher_'+tag] = (raw[:,j,0]-raw[:,j,1]).mean()
        r['split_gain_'+tag] = (raw[:,j,0]-raw[:,j,8]).mean()
        r['less_excess_'+tag] = (np.maximum(0,paid[:,j,8]-paid[:,j,1])-
                                 np.maximum(0,paid[:,j,0]-paid[:,j,1])).mean()
        expected = np.array([sq[:,0].mean(), sq[np.arange(n),proposal[:,j]].mean(),sq[:,3].mean()])
        rand.append((.24-expected[paid[:,j,0]]-fee[:,j,0]).mean())
    r.update(vs_random=m['reward']-np.mean(rand), O_rise=r['O_high']-r['O_low'],
             paid_drop=r['paid_low']-r['paid_high'],mac_ratio=m['mac']/u['mac'],
             charged_vs_teacher=m['charged']-u['charged'],split_gain=m['reward']-f['reward'],
             less_excess=f['excess']-m['excess'],mse_change=m['mse']-f['mse'],
             charge_gain=m['charged']-f['charged'],
             charged_vs_rule=m['charged']-metrics['rule']['charged'])

    for j,k in enumerate(('C','I')):
        keep = (a[:,:,0]>0)&(proposal==j+1)
        r['paid_'+k] = int(keep.sum())
        end = forced[:,:,j]
        score = .24-sq[np.arange(n)[:,None],end]-np.where(end==3,2,1)*T[None,:]
        r['mandatory_vs_'+k] = (raw[:,:,4]-score).mean()
    counts = np.bincount(a[:,:,0].ravel(),minlength=4)
    for k,v in zip(('O','C','I','both'),counts):
        r['n_'+k] = int(v)
    limits = dict(vs_teacher=-.002, O_rise=.10, paid_drop=.25, vs_force_first=.002,
                  vs_force_second=.002, vs_O=.01, vs_blind=.002, vs_random=.005)
    r['passed'] = int(all(r[key]>=v for key,v in limits.items()) and r['mac_ratio']<=.25 and
                      r['charged_vs_teacher']>0 and min(counts)>=200)
    r['both'] = int(r['passed'] and min(r['paid_C'],r['paid_I'])>=200)
    return r


def audit(folder):
    with open(folder/'lines.csv') as f:
        lines = list(csv.DictReader(f))
    with open(folder/'policies.csv') as f:
        details = list(csv.DictReader(f))
    assert len(lines)==39 and len(details)==351
    summary = json.loads((folder/'summary.json').read_text())
    versions = json.loads((folder/'versions.json').read_text())
    assert tuple(versions['policies'])==ARMS and versions['width']==W
    rows = {(int(r['seed']),r['panel']):r for r in lines}
    policies = {(int(r['seed']),r['panel'],r['arm']):r for r in details}
    output = {panel:[] for panel in PANELS}
    near = 0
    deviation = 0.
    for seed in SEEDS:
        with np.load(folder/f'line{seed}.npz',allow_pickle=False) as src:
            z = {k:src[k] for k in src}
        assert int(z['seed'])==seed and int(z['key'])==seed-8000
        equal(z['tariffs'],T)
        core = source(1,seed-8000,z['core_digest'].item())
        teacher = source(5,seed-4000,z['teacher_digest'].item())
        for stage,name in [(1,'second'),(2,'first')]:
            r = np.random.default_rng([seed,stage+20])
            equal(z[name+'_action'],r.integers(1,3,size=65536,dtype=np.int8))
            for key in ('weighted','flat'):
                assert z[key+'_'+name+'_target_digest']==z['full_'+name+'_target_digest']
            validate_weights(seed,stage,name,z,teacher,core,r)
        for key in ('0.weight','0.bias','2.weight','2.bias'):
            for arm in ('split','joint'):
                np.testing.assert_array_equal(z['flat_second_'+key],z[arm+'_second_'+key])
        for panel in PANELS:
            x,y,k,fresh = original_draw(seed,panel)
            for field,value in zip(('x','y','offer','fresh'),(x,y,k,fresh)):
                equal(z[panel+'_'+field],value)
            p,a,prop = [z[panel+'_'+field] for field in ('p','choices','proposal')]
            alt,forced = [z[panel+'_'+field] for field in ('joint_proposal','both_forced')]
            assert alt.shape==(len(x),3) and np.isin(alt,[1,2]).all()
            assert forced.shape==(len(x),3,2)
            assert np.isin(forced[:,:,0],[1,3]).all() and np.isin(forced[:,:,1],[2,3]).all()
            assert a.shape==(len(x),3,16) and np.isin(a,[0,1,2,3]).all()
            assert prop.shape==(len(x),3) and np.isin(prop,[1,2]).all()
            dev = abs(forecasts(core,x,k,fresh)-p).max()
            assert dev<2e-6
            deviation = max(deviation,dev)
            near += validate_decisions(x,p,k,a,prop,alt,forced,z,teacher)
            rec = score(y,p,a,prop,forced,{arm:policies[seed,panel,arm] for arm in W})
            assert len(y)==int(rows[seed,panel]['n'])
            validate_row(rec,rows[seed,panel],('seed','panel','n'))
            output[panel].append(rec)
    for panel,rs in output.items():
        s = summary['panels'][panel]
        passing = sum(r['passed'] for r in rs)
        assert s['passing']==passing and set(s['estimates'])==set(rs[0])-{'passed','both'}
        assert s['both']==sum(r['both'] for r in rs)
        for key,saved in s['estimates'].items():
            values = np.array([r[key] for r in rs])
            m = values.mean()
            h = 2.178813*np.sqrt(np.sum((values-m)**2)/(13*12))
            equal(saved,[m,m-h,m+h])
        lo = {k:v[1] for k,v in s['estimates'].items()}
        gain = all(lo[k]>0 for k in ('charged_vs_teacher','vs_random','vs_O','vs_blind',
                                      'vs_force_first','vs_force_second'))
        assert s['preserved']==(passing>=10 and gain and lo['vs_teacher']>-.002)
        print(panel,'passed',passing,'of 13')
    held = summary['panels']['held']
    h = held['estimates']

    checks = dict(preserved=held['preserved'],paid_both=held['both']>=10,
                  useful_C=h['vs_force_I'][1]>0,useful_I=h['vs_force_C'][1]>0)
    assert all(checks.values())==summary['primary']
    checks.update(gain=h['split_gain'][1]>0,less_excess=h['less_excess'][1]>0,
                  accuracy_guard=h['mse_change'][2]<.002,
                  base_guard=summary['panels']['base']['estimates']['split_gain'][1]>-.002)
    assert checks==summary['checks'] and all(checks.values())==summary['separation']
    assert summary['additional']=={k:h[k][1]>0 for k in
                                 ('vs_flat','vs_weighted','vs_direct','charged_vs_rule')}
    print('Training band counts and mean weights verified within tolerances for both decisions')
    print('Max absolute forecast deviation',deviation,'NumPy near-tie decision discrepancies',near)
    print('Verified 106,496 snapshots at three tariffs, 39 line rows, 351 policy rows, intervals and decisions')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    audit(Path(sys.argv[1]))
