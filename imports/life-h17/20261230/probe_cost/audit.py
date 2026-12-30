"""H17-P audit from the numeric journal. No simulator or controller imports."""
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import json
import sys
import numpy as np
from scipy import stats


def compare(actual,expected,path='summary'):
    if isinstance(expected,dict):
        assert isinstance(actual,dict) and set(actual)==set(expected),(path,set(actual)^set(expected))
        return sum(compare(actual[k],x,path+'.'+k) for k,x in expected.items())
    if isinstance(expected,list):
        assert isinstance(actual,list) and len(actual)==len(expected),path
        return sum(compare(a,x,path+'.'+str(i)) for i,(a,x) in enumerate(zip(actual,expected)))
    if isinstance(expected,float):
        assert isinstance(actual,float) and abs(actual-expected)<1.e-10,(path,actual,expected)
    else:
        assert type(actual)==type(expected) and actual==expected,(path,actual,expected)
    return 1


def family(rows):
    assert len(rows)==2
    table = {}
    for key,v in rows.items():
        assert len(v)==128 and all(np.isfinite(v))
        m = mean(v)
        se = stdev(v)/sqrt(128)
        if se:
            p = float(stats.ttest_1samp(v,0).pvalue)
            lo,hi = stats.t.interval(.95,df=127,loc=m,scale=se)
        else:
            p = float(m==0.)
            lo = hi = m
        groups = [float(mean(v[i:i+32])) for i in range(0,128,32)]
        table[key] = dict(mean=float(m),low=float(lo),high=float(hi),p=p,series=groups,
                          positive=int(sum(x>0 for x in v)))
    threshold = 2*min(r['p'] for r in table.values())
    for r in table.values():
        holm = min(1.,max(r['p'],threshold))
        r['holm'] = holm
        r['passed'] = bool(holm<=.05 and r['low']>0 and sorted(r['series'])[1]>0.)
    return table


def tariffs(n):
    # Terms for each primitive separately, cost in MACs.
    a,b = n*(6+n),(n+3)*(9+n)
    old = 10*24*a
    for u in (a,b):
        old += 2*16*10*3*u + 24*10*u + 16*10*u
    target = min(range(2,7),key=lambda count:abs(count*a-2*b))
    assert target=={3:5,6:4}[n]
    assert abs(target*a-2*b)<=.07*min(target*a,2*b)
    extra = (target-2)*16*10*3*a + (24+16)*10*a
    return target,old,old+extra


def verify_cost(steps,mac,n,charge,memory):
    step = (n*n+6*n)*10*40*3
    assert int(steps)==steps>0
    assert mac==steps*step+charge+memory+120000
    assert 0<=810000-charge-memory-steps*step<step


def load(path):
    with np.load(path/'records.npz',allow_pickle=False) as archive:
        z = dict(archive)
        assert len(z)==len(archive.files)
    dims = dict(seeds=(2,),width=(),law=(),extra=(),signals=(3,2),actions=(2,),ledger=(4,2,4,4))
    for k,shape in dims.items():
        assert z[k].shape==(128,*shape),k
        assert z[k].dtype==(np.float64 if k in ('signals','ledger') else np.int64),k
    assert all(np.isfinite(v).all() for v in z.values())
    assert (z['signals']>=0).all() and (z['ledger']>=0).all()
    return z


def verify(z):
    decisions = []
    cost = np.empty((128,4,2))
    old = np.empty((128,4,2,4))
    for i,rec in enumerate(z['ledger']):
        seed,num = 171301+i//32,i%32
        assert tuple(z['seeds'][i])==(seed,num)
        assert z['law'][i]==np.random.default_rng([seed,num,0,1]).integers(2)
        n = 6 if num%2 else 3
        assert z['width'][i]==n
        count,orig,matched = tariffs(n)
        assert z['extra'][i]==count-2
        # Both tests reuse G. The second test changes only the F observation.
        f,g,later = [4*c+o for c,o in z['signals'][i]]
        choices = [int(f>g),int(later>g)]
        assert list(z['actions'][i])==choices
        decisions.append(choices)
        for plan,act in np.ndindex(4,2):
            losses = []
            for t,(curr,prev,mac,steps) in enumerate(rec[plan,act]):
                charge = (0,orig,orig,matched)[plan] if t==0 else 0
                verify_cost(steps,mac,n+3*act,charge,12000 if t==0 else 0)
                losses.append(float((4*curr+prev)/5+mac/2.e9))
                old[i,plan,act,t] = prev
            cost[i,plan,act] = mean(losses)
        # G is trained twice in both trials. When the added expense does not
        # remove a working update for G, every subsequent G exam must match.
        if rec[2,1,0,3]==rec[3,1,0,3]:
            np.testing.assert_array_equal(rec[2,1,:,:2],rec[3,1,:,:2])
        # Reset and ordinary inheritance differ only in the deployed state.
        np.testing.assert_array_equal(rec[1,:,:,2:],rec[2,:,:,2:])
    print('128 seeds and laws, 256 decisions, 4096 continuation budgets verified')
    return np.array(decisions),cost,old


def analyze(choices,cost,old):
    full,matched,best = [],[],[]
    base = []
    for (early,late),loss in zip(choices,cost):
        base.append(float(loss[2,early]))
        full.append(float(loss[3,early]))
        matched.append(float(loss[3,late]))
        best.append(int(loss[3,1]<loss[3,0]))
    def difference(x,y):
        return [float(a-b) for a,b in zip(x,y)]
    main = family(dict(carry=difference(cost[:,1,1],cost[:,2,1]),
                       decision=difference(full,matched)))
    controls = family(dict(original=difference(base,matched),
                           fixed=difference(cost[:,0,0],matched)))
    a,b = choices.T
    changes = int(sum(a!=b))
    coverage = changes>=12 and 12<=int(sum(b))<=116
    good = coverage and all(r['passed'] for r in main.values())
    practical = good and all(r['passed'] for r in controls.values())
    previous = [[float(mean(old[:,p,k,2:].ravel())) for k in (0,1)] for p in range(4)]
    avg = [[float(mean(cost[:,p,k])) for k in (0,1)] for p in range(4)]
    return dict(primary=good,practical=practical,coverage=coverage,
                early_growth=int(sum(a)),late_growth=int(sum(b)),changed=changes,
                best_growth=sum(best),early_correct=int(sum(a==best)),late_correct=int(sum(b==best)),
                main=main,controls=controls,old=previous,mean_loss=avg,
                policy_loss=list(map(mean,(base,full,matched))))


def audit(path):
    if not __debug__:
        raise ValueError('Assertions required')
    d = load(path)
    choices,cost,old = verify(d)
    report = analyze(choices,cost,old)
    count = compare(json.loads((path/'summary.json').read_text()),report)
    print('Four paired comparisons, two Holm families, coverage and',count,'summary fields checked')
    print('primary',report['primary'],'practical',report['practical'])


def rebuild(data):
    """Independent D0 implementation to check transfer, grading and default training."""
    assert data['accepted'].shape==(128,230) and data['fixed'].shape==(128,4)
    def world(r,count,law):
        p = r.uniform(-.85,.85,(count,2))
        v = r.uniform(-.6,.6,(count,2))
        xs,ys = [],[]
        for u in r.uniform(-1,1,(count,10,2)).swapaxes(0,1):
            xs.append(np.hstack((p,u)))
            if law:
                v = .45*v+.75*u+.24*p[:,::-1]
                p = np.tanh(1.05*p+.60*v+1.1*(p[:,::-1]*u)+.35*np.sin(4*p[:,::-1]+2*u))
            else:
                v = .58*v+.55*u
                p = np.tanh(.55*p+.71*v)
            ys.append(p)
        return np.stack(xs),np.stack(ys)

    def fresh(r,m):
        return [r.normal(0,.35,(m,4)), r.normal(0,.2/np.sqrt(m),(m,m)),
                r.normal(0,.3,(2,m)),np.zeros(m),np.zeros(2)]

    def step(net,samples,update=False):
        a,b,c,d,e = net
        x,y = samples
        h = [np.zeros((x.shape[1],len(d)))]
        for t in range(10):
            h.append(np.tanh(x[t] @ a.T+h[-1] @ b.T+d))
        residual = np.stack(h[1:]) @ c.T+e-y
        if not update:
            return float(np.mean(np.square(residual)))
        grad = [np.zeros_like(p) for p in net]
        state = 0.
        for t in range(9,-1,-1):
            dy = residual[t]*(2/residual.size)
            grad[4] += dy.sum(0)
            grad[2] += dy.T @ h[t+1]
            dz = (dy @ c+state)*(1-h[t+1]**2)
            grad[0] += dz.T @ x[t]
            grad[1] += dz.T @ h[t]
            grad[3] += dz.sum(0)
            state = dz @ b
        rate = .06/max(1.,np.sqrt(sum(float(np.sum(g*g)) for g in grad)))
        for p,g in zip(net,grad):
            p -= rate*g

    maxima = dict(signals=0.,fixed=0.,accepted=0.,exam=0.)
    def check(key,x,y):
        err = float(np.max(np.abs(np.asarray(x)-y)))
        assert err<=1.e-12,(key,err)
        maxima[key] = max(maxima[key],err)

    updates = 0
    for i,(seed,num) in enumerate(data['seeds']):
        n,law = data['width'][i],data['law'][i]
        def rand(key):
            return np.random.default_rng([seed,num,0,key])
        f = fresh(rand(0),n)
        for k in range(100,112):
            step(f,world(rand(k),40,0),True)
        parent = [p.copy() for p in f]
        g = fresh(rand(30),n+3)
        g[0][:n] = f[0]
        g[1][:n] = np.pad(f[1],((0,0),(0,3)))
        g[2] = np.pad(f[2],((0,0),(0,3)))
        g[3][:n] = f[3]
        g[4][:] = f[4]
        trial = world(rand(50),16,law)
        checks = [world(rand(51),24,law),world(rand(52),16,0)]
        for model in (f,g):
            step(model,trial,True)
            step(model,trial,True)
        out = [[step(model,batch) for batch in checks] for model in (f,g)]
        for _ in range(data['extra'][i]):
            step(f,trial,True)
        out.append([step(f,batch) for batch in checks])
        check('signals',out,data['signals'][i])
        batch = world(rand(10),40,law)
        exams = [world(rand(20),96,law),world(rand(21),96,0)]
        rec = data['fixed'][i]
        verify_cost(rec[3],rec[2],n,0,0)
        for model,k in ((parent,rec[3]),(g,data['ledger'][i,2,1,0,3])):
            for _ in range(int(k)):
                step(model,batch,True)
                updates += 1
        check('fixed',[step(parent,exam) for exam in exams],rec[:2])
        params = np.concatenate([p.ravel() for p in g])
        check('accepted',np.pad(params,(0,230-params.size)),data['accepted'][i])
        check('exam',[step(g,exam) for exam in exams],data['ledger'][i,2,1,0,:2])
    print('128 trials, 128 fixed-width starts, 128 accepted G states,',updates,'working updates checked')
    print('Maximum independent reconstruction gaps',maxima)


if __name__=='__main__':
    root = Path(sys.argv[1])
    audit(root)
    rebuild(load(root))
    print('PASS')
