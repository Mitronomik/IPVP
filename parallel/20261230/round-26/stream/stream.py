"""H26-C. Adapt predictors from a stream with delayed, action-invertible feedback."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student

PANELS = dict(long=(266101,4,8),fast=(266201,1,3))
WIDTH = np.array([8,32])
NAMES = ['full','recent','F','G','no_R','no_G','mix']
PRICE = .0001


def environment(seed,i,low,high):
    rng = np.random.default_rng([seed,i])
    seq = []
    order = [0,1,0,2]
    while len(seq)<50:
        law = order.pop(0) if order else (seq[-1]+rng.integers(1,3))%3
        seq.extend([law]*rng.integers(low,high+1))
    law = np.array(seq[:50])
    angle = rng.uniform(-np.pi,np.pi)
    c,s = np.cos(angle),np.sin(angle)
    x = rng.uniform(-1,1,(50,24,2))
    u,v = (x @ np.array([[c,-s],[s,c]])).transpose(2,0,1)
    f = np.choose(law[:,None],[.4*np.tanh(u+v),.4*np.sin(3*u-v),.4*np.cos(2*v+u)])
    noise = rng.normal(0,.04,u.shape)
    W = rng.normal(size=(3,32))*np.array([2.,2.,1.])[:,None]
    return dict(x=x,law=law,angle=angle,f=f,noise=noise,W=W)


def fit(a,y,w):
    # Fixed tanh features; both output layers see exactly the same examples.
    z = a[:,:w]
    beta = np.linalg.solve(z.T @ z+.1*np.eye(w),z.T @ y)
    return np.pad(beta,(0,32-w))


def choose(recent,pred):
    return np.array([pred.argmin(),recent.argmin(),0,1,pred[:2].argmin(),
                     2*pred[::2].argmin(),3])


def stream(data):
    x = data['x']
    a = np.tanh(np.concatenate((x,np.ones(x.shape[:2]+(1,))),axis=2) @ data['W'])
    signal = data['f']+data['noise']
    seen = list(signal[:2])
    bank = []
    gram = np.eye(7)*.5
    rhs = np.zeros(7)
    log = []
    for t in range(2,50):
        past = a[t-2:t].reshape(48,32)
        y = np.concatenate(seen[-2:])
        outputs = [fit(past[:36],y[:36],w) for w in WIDTH]
        def validation(b,w):
            return ((past[36:] @ b-y[36:])**2).mean()+PRICE*w/8
        pool = bank or [(outputs[0],8,-1)]
        saved,w,origin = min(pool,key=lambda p: validation(p[0],p[1]))
        weights = np.array([*outputs,saved])
        size = np.array([8,32,w])
        price = PRICE*size/8
        residual = past[36:] @ weights.T-y[36:,None]
        recent = (residual**2).mean(0)+price
        early = (residual[:6]**2).mean(0)
        late = (residual[6:]**2).mean(0)
        features = np.column_stack((np.eye(3),early,late,np.abs(residual.mean(0)),size/32))
        beta = np.linalg.solve(gram,rhs)
        pred = recent+features @ beta
        act = choose(recent,pred)
        k = recent[:2].argmin()
        bank = (bank+[(outputs[k],WIDTH[k],(t-2)*2+k)])[-8:]
        # Commit before the next observations. Only Full feedback is needed.
        cmd = -a[t] @ weights.T
        cmd = np.column_stack((cmd,cmd[:,:2].mean(1)))
        actual = cmd[:,act[0]]
        measured = signal[t]+actual
        observation = measured-actual
        seen.append(observation)
        mse = ((cmd+observation[:,None])**2).mean(0)
        cost = mse+np.append(price,5*PRICE)
        log.append(dict(out=weights[:2],origin=origin,meta=beta,est=pred,val=recent,
                        act=act,width=np.append(size,40),mse=mse,J=cost,measured=measured))
        gram += features.T @ features
        rhs += features.T @ (cost[:3]-recent)
    return {k:np.stack([r[k] for r in log]) for k in log[0]}


def summary(d):
    act = d['act']
    def each(key):
        return np.take_along_axis(d[key],act,axis=2)
    J = each('J')
    by = J.mean(1)
    rows = {}
    for j,key in enumerate(NAMES[1:],1):
        diff = by[:,j]-by[:,0]
        mean = float(diff.mean())
        se = diff.std(ddof=1)/np.sqrt(len(diff))
        half = float(student.isf(.025,127)*se)
        p = float(2*student.sf(abs(mean)/se,127)) if se else float(mean==0)
        rows[key] = dict(mean=mean,low=mean-half,high=mean+half,p=p,series=diff.reshape(4,32).mean(1).tolist())
    bound = 0.
    for i,r in enumerate(sorted(rows.values(),key=lambda z:z['p'])):
        bound = min(1.,max(bound,(6-i)*r['p']))
        r.update(holm=bound,passed=bool(r['low']>0 and bound<=.05 and sum(x>0 for x in r['series'])>=3))
    # First return to A, then following blocks until next switch.
    change = np.cumsum(d['law'][:,1:]!=d['law'][:,:-1],axis=1)[:,1:]
    returned = change==2
    first = returned&(d['law'][:,2:]!=d['law'][:,1:-1])
    assert np.all(first.sum(1)==1)
    def table(a):
        return dict(zip(NAMES,a.tolist(),strict=True))
    return dict(tests=rows,passed=all(r['passed'] for r in rows.values()),
                J=table(by.mean(0)),MSE=table(each('mse').mean((0,1))),width=table(each('width').mean((0,1))),
                choices=table(np.eye(4,dtype=int)[act].sum((0,1))),
                oracle=float(d['J'][:,:,:3].min(2).mean()),
                first_return_MSE=table(each('mse')[first].mean(0)),
                later_return_MSE=table(each('mse')[returned&~first].mean(0)),
                later_blocks=int((returned&~first).sum()))


def main(out):
    out.mkdir(exist_ok=False)
    report = {}
    for name,(base,low,high) in PANELS.items():
        rows = []
        for seed in range(base,base+4):
            for i in range(32):
                data = environment(seed,i,low,high)
                rows.append(dict(**data,**stream(data),key=(seed,i)))
        d = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
        np.savez_compressed(out/(name+'.npz'),**d)
        report[name] = summary(d)
        print(name,len(rows),'lines, 48 decisions, 1152 measurements per line',flush=True)
    report['passed'] = all(r['passed'] for r in report.values())
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B stream.py NEW_OUTPUT')
    main(Path(sys.argv[1]))
