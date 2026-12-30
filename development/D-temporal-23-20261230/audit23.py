"""Independent check of all readouts against original policy trajectories and observations."""
import hashlib
from itertools import groupby
import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats

EQ = np.testing.assert_array_equal
POLICIES = ['full','h22','threshold','calibrated','rare','clock','nohistory','hold',
            'seed1','seed2','seed3','paced']
TESTS = ['drop','recovery','additional_history','useful_h22','useful_calibrated',
         'useful_nohistory','loss_h22','loss_calibrated','loss_nohistory']
METRICS = ['wrong_entry','tried','fell_back','last_three','exact_three','cheaper','useful','exact_useful']


def check(have, want):
    if isinstance(want,dict):
        assert have.keys() == want.keys()
        for k in want:
            check(have[k],want[k])
    elif isinstance(want,(float,np.floating)) or (
        isinstance(want,np.ndarray) and want.dtype.kind == 'f'
    ):
        np.testing.assert_allclose(have,want,rtol=3e-11,atol=2e-15)
    else:
        EQ(have,want)


def test_family(summary, vectors, names):
    p = []
    margins = []
    for v in vectors.T:
        if np.ptp(v):
            test = stats.ttest_1samp(v,0.)
            p.append(float(test.pvalue))
            margins.append(test.confidence_interval())
        else:
            p.append(float(v[0]==0.))
            margins.append((v[0],v[0]))
    order = np.argsort(p)
    adjusted = np.minimum(1,np.maximum.accumulate(np.sort(p)*np.arange(len(p),0,-1)))
    passed = []
    for key,v,raw,lim,adj in zip(names,vectors.T,p,margins,adjusted[order.argsort()]):
        means = v.reshape(4,32).mean(axis=-1)
        good = bool(adj<=.05 and lim[0]>0 and (means>0).sum()>=3)
        check(summary[key],dict(mean=v.mean(),series=means,low=lim[0],high=lim[1],p=raw,
                                holm=adj,lines=128,positive=(v>0).sum(),
                                negative=(v<0).sum(),passed=good))
        passed.append(good)
    return all(passed)



def replay(d):
    # Reconstruct the observations in chronological order, respecting the chosen probes.
    q = d['route']
    action = np.zeros_like(q)
    j = np.empty_like(d['J'])
    observed = np.full(q.shape,-1,int)
    err = np.empty_like(j)
    i = np.arange(len(q))[:,None,None]
    w = np.arange(10)[None,:,None]
    for t in range(48):
        r = q[:,:,t]
        given = d['proposal'][i,w,t,r]
        old = action[:,:,t-1]
        a = np.where(given==-1,old,given)
        paid = r>1
        obs = d['diag'][i,w,t,np.maximum(0,r.astype(int)-2)]
        observed[:,:,t] = np.where(paid,obs,-1)
        err[:,:,t] = d['loss'][i,w,t,a]
        j[:,:,t] = err[:,:,t]+.0006*paid+.00025*(old!=a)
        action[:,:,t] = a
    EQ(action,d['action'])
    check(d['J'],j)
    return action,j,observed,err


def earliest(mask):
    return next((t for t,ok in enumerate(mask) if ok),-1)


def lag(route,t):
    if t<0:
        return 6
    return next((dt for dt,x in enumerate(route[t:t+6]) if x>1),6)


def pairs(d,obs):
    q = d['route']
    n,_,_,m = q.shape
    names = ('spent','paused','delay','bought','from_boundary','after_change',
             'after_conflict','conflict_ready','changed_at')
    z = {name:np.zeros((n,2,2,m),bool if name=='paused' else int) for name in names}
    z['anchor'] = np.full((n,2),-1,int)
    for i,(drop,recovery) in enumerate(d['bounds']):
        for p,(g,lo,hi) in enumerate(((drop,0,6),(recovery,7,0))):
            a,b = d['cue'][i,lo],d['cue'][i,hi]
            EQ(a[:g],b[:g])
            u = next((t for t in range(g,g+6) if a[t]!=b[t]),-1)
            z['anchor'][i,p] = u
            cut = u if u>=0 else g+6
            EQ(q[i,lo,:cut],q[i,hi,:cut])
            for side,w in enumerate((lo,hi)):
                cue = d['cue'][i,w]
                changed = next((t for t in range(g,g+6) if cue[t]!=cue[t-1]),-1)
                for k,r in enumerate(q[i,w].T):
                    diag = obs[i,w,:,k]
                    ready = next((t+1 for t in range(g,g+6) if 0<=diag[t]!=cue[t]),-1)
                    values = ((r[:g]>1).sum(),max(r[g-4:g])<=1,lag(r,u),
                              (r[g:g+6]>1).sum(),lag(r,g),lag(r,changed),lag(r,ready),ready,changed)
                    for key,v in zip(names,values):
                        z[key][i,p,side,k] = v
    z['response'] = np.diff(z['delay'],axis=2)[:,:,0]
    return z


def hidden(d,a,diag,loss):
    q = d['route']
    z = {key:np.empty((len(q),12),int) for key in ('feedback','quiet_delay','hidden_delay','available')}
    for i,s in enumerate(d['switch']):
        for k in range(12):
            u = next((t for t in range(48) if any(v[i,8,t,k]!=v[i,9,t,k]
                         for v in (a,diag,loss))),-1)
            assert u==-1 or u>=s
            cut = 48 if u<0 else u+1
            EQ(q[i,8,:cut,k],q[i,9,:cut,k])
            z['feedback'][i,k] = u
            z['available'][i,k] = min(6,48-cut)
            z['hidden_delay'][i,k] = lag(q[i,9,:,k],cut)
            z['quiet_delay'][i,k] = lag(q[i,8,:,k],cut)
    return z


def retention(d,action,charges):
    classes = [-1,0,0,0,0,0,0,1,2]
    keys = ('runs','flags','bill','frozen','first_hit','first_probe','first_stable')
    z = {k:[] for k in keys}
    use = np.zeros((len(action),12))
    cost = np.zeros_like(use)
    counts,ticks = np.zeros((2,len(action)),int)
    for i,causes in enumerate(d['cause'][:,0]):
        at = 0
        cue = d['cue'][i,0]
        for new,items in groupby(causes):
            start = at
            at += len(list(items))
            if start==0 or at-start<3:
                continue
            v = next((t for t in range(max(start,2),at) if cue[t]!=cue[t-1]),-1)
            z['runs'].append([i,start,at,causes[start-1],new,v])
            counts[i] += 1
            if v>=0:
                ticks[i] += at-v
            rows = []
            for k in range(12):
                if v<0:
                    rows.append(([False]*8,0.,0.,-1,-1,-1))
                    continue
                prev = action[i,0,v-1,k]
                wrong = classes[prev]!=new
                path = action[i,0,v:at,k]
                hit = [classes[a]==new for a in path]
                first = earliest(hit)
                relapse = first>=0 and not all(hit[first:])
                held = len(hit)>=3 and all(hit[-3:])
                exact = held and (new!=0 or all(a==b+1 for a,b in
                                                zip(path[-3:],d['target'][i,0,at-3:at])))
                bill = sum(charges[i,0,v:at,k])
                frozen = sum(d['loss'][i,0,v:at,prev])
                saving = bill<frozen-1e-14
                good = wrong and held and saving
                fields = [wrong,first>=0,relapse,held,exact,saving,good,good and exact]
                use[i,k] += good
                cost[i,k] += bill
                paid = earliest(d['route'][i,0,v:at,k]>1)
                stable = -1
                if held:
                    stable = 1+max((t for t,ok in enumerate(hit) if not ok),default=-1)
                rows.append((fields,bill,frozen,first,paid,stable))
            for key,values in zip(keys[1:],zip(*rows)):
                z[key].append(values)
        if counts[i]:
            use[i] /= counts[i]
        if ticks[i]:
            cost[i] /= ticks[i]
    return dict(**{k:np.asarray(v) for k,v in z.items()},useful=use,J=cost,counts=counts,ticks=ticks)


def compare_policy(z,info,j):
    def describe(x):
        return dict(n=len(x),purchased=(x<6).sum(),mean_delay=x.mean() if len(x) else None)
    fields = dict(zip(METRICS,z['flags'][:,j].sum(0)))
    selectable = z['available'][:,j]==6
    fields.update(useful_rate=z['useful'][:,j].mean(),J=z['J'][:,j].mean(),
                  hidden=describe(z['hidden_delay'][selectable,j]),
                  quiet=describe(z['quiet_delay'][selectable,j]),
                  no_feedback=(z['feedback'][:,j]<0).sum())
    for p,label in enumerate(('drop','recovery')):
        row = dict(response=z['response'][:,p,j].mean())
        for s,side in enumerate(('L','H')):
            v = {k:a[:,p,s,j] for k,a in z.items() if a.ndim==4}
            valid = z['anchor'][:,p]>=0
            offset = v['from_boundary']
            row[side] = dict(anchor=describe(v['delay'][valid]),no_budget=(v['spent']>=16).sum(),
                    purchases=v['bought'].mean(),from_boundary=describe(offset),
                    after_pause=describe(offset[v['paused']]),
                    after_prior_purchase_and_pause=describe(offset[v['paused']&(v['spent']>0)]),
                    after_change=describe(v['after_change'][v['changed_at']>=0]),
                    after_conflict=describe(v['after_conflict'][v['conflict_ready']>=0]))
        fields[label] = row
    check(info,fields)


def evaluate(d,saved,summary):
    EQ(d['modes'],POLICIES)
    a,j,obs,err = replay(d)
    z = dict(seeds=d['seeds'],bounds=d['bounds'],switch=d['switch'],**pairs(d,obs),
             **hidden(d,a,obs,err),**retention(d,a,j))
    response = z['response']
    gain = (response[:,:,0]-response[:,:,6]).mean(1)
    z['contrast'] = np.column_stack((response[:,:,0],gain,
                      z['useful'][:,:1]-z['useful'][:,[1,3,6]],z['J'][:,[1,3,6]]-z['J'][:,:1]))
    check(saved,z)
    main = test_family(summary['main'],z['contrast'][:,:3],TESTS[:3])
    practical = test_family(summary['controls'],z['contrast'][:,3:],TESTS[3:])
    assert summary['primary']==main
    assert summary['practical']==(main and practical and z['counts'].min()>0)
    changed = np.diff(d['cause'][:,0],axis=1)[:,1:]!=0
    signal = np.diff(d['cue'][:,0],axis=1)[:,1:]!=0
    stop,v = z['runs'][:,[2,5]].T
    values = dict(segments=len(v),no_segment=(z['counts']==0).sum(),ticks=z['ticks'].sum(),
                  no_suffix=(z['ticks']==0).sum(),missing_signal=(v==-1).sum(),
                  late_signal=((v>=0)&(stop-v<3)).sum(),changes=changed.sum(),
                  change_signal=signal[changed].sum(),stable=(~changed).sum(),
                  stable_signal=signal[~changed].sum())
    for key,value in values.items():
        check(summary[key],value)
    for j,key in enumerate(POLICIES):
        compare_policy(z,summary['policies'][key],j)
    print(len(z),'arrays,',len(v),'runs,',len(TESTS),'paired contrasts and 12 policies verified')


def audit(root,out):
    summary = json.loads((out/'summary.json').read_text())
    EQ(summary['modes'],POLICIES)
    EQ(summary['pairs'],[[0,6],[7,0]])
    EQ(summary['fields'],METRICS)
    EQ(summary['contrasts'],TESTS)
    for name in ('test','confirm'):
        path = root/(name+'.npz')
        print(name)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==summary['inputs'][path.name]
        with np.load(path,allow_pickle=False) as raw,np.load(out/path.name,allow_pickle=False) as saved:
            evaluate(dict(raw),dict(saved),summary[name])
    for key in ('primary','practical'):
        assert summary[key]==(summary['test'][key] and summary['confirm'][key])
    assert summary['passed']==summary['practical']
    print('D-temporal response',summary['primary'],'practical',summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit23.py LIFE_RESULTS OWN_RESULTS')
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
