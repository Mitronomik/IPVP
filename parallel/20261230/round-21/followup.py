"""H21-P. Fixed-policy transfer with different spending constraints and evidence ablations."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import t as student

MODES = ('full','no_outcome','no_traces','paced','clock')


def path(m,d,w,mode):
    n,nw,ticks = d['cue'].shape
    active = np.zeros((n,nw),int)
    spent = np.zeros_like(active)
    trace = np.zeros((*active.shape,6))
    prev = np.full_like(active,-1)
    rows = []
    for t in range(ticks):
        cue = d['cue'][:,:,t]
        x = m.features(d['alarm'][:,t],d['sigma'][:,t],d['width'],active,cue,d['loc'][:,t],trace)
        if mode=='no_outcome':
            x[...,[ -6,-4,-3,-1 ]] = 0
        if mode=='no_traces':
            x[...,-6:] = 0
        prior = np.concatenate([np.zeros_like(cue[...,None]),m.forward(w,x)/100],axis=-1)
        if t==0:
            prior[...,1] = np.inf
        cap = 1+t//3 if mode=='paced' else 16
        prior[...,2:] = np.where((spent<cap)[...,None],prior[...,2:],np.inf)
        if mode=='clock':
            if t%3:
                prior[...,2:] = np.inf
            else:
                prior[...,:2] = np.inf
        q = prior.argmin(-1)
        spent += (q>=2)
        assert np.all(spent<=cap)
        new = m.take(d['proposal'][:,:,t],q)
        new = np.where(new<0,active,new)
        mse = m.take(d['loss'][:,None,t],new)
        bill = mse+m.COST*(q>=2)+m.FEE*(new!=active)
        selected = np.where(q>=2,m.take(d['diag'][:,None,t],np.maximum(0,q-2)),-1)
        trace = m.update(trace,q,selected,cue,mse,prev)
        rows.append((q,new,bill))
        active,prev = new,cue
    return tuple(np.stack(z,axis=2) for z in zip(*rows))


def windows(x,bounds):
    def effect(world,phase):
        # x line,world,tick,policy. Shared prefix, different reliability.
        index = bounds[:,phase,None]+np.arange(6,12)
        i = np.arange(len(bounds))[:,None]
        return (x[i,world,index].astype(float)-x[i,1,index]).mean(1)
    return effect(2,0),effect(0,1)


def summarize(d):
    route,act,bill = d['route'],d['action'],d['J']
    old = np.zeros_like(act)
    old[:,:,1:] = act[:,:,:-1]
    read = route==1
    change = read&(act!=old)
    j = bill.mean((1,2))
    down,up = windows(read,d['bounds'])
    down_change,up_change = windows(change,d['bounds'])
    contrasts = dict(paced_full=j[:,0]-j[:,3],paced_clock=j[:,4]-j[:,3],
                     outcome=j[:,1]-j[:,0],traces=j[:,2]-j[:,0],
                     response_drop=down[:,0]-down[:,1],response_return=up[:,0]-up[:,1],
                     actual_return=up_change[:,0])
    tests = {}
    for key,v in contrasts.items():
        avg = float(v.mean())
        se = float(v.std(ddof=1)/np.sqrt(len(v)))
        half = student.isf(.025,127)*se
        pv = 2*student.sf(abs(avg)/se,127) if se else float(avg==0)
        tests[key] = dict(mean=avg,low=avg-half,high=avg+half,p=pv,series=v.reshape(4,32).mean(1).tolist())
    p = 0.
    for i,r in enumerate(sorted(tests.values(),key=lambda x:x['p'])):
        p = min(1.,max(p,(len(tests)-i)*r['p']))
        r.update(holm=p,passed=bool(r['low']>0 and p<=.05 and sum(x>0 for x in r['series'])>=3))
    spent = (route>=2).cumsum(axis=2)
    summary = {}
    for i,k in enumerate(MODES):
        s = spent[...,i]
        before = np.take_along_axis(s[:,0],d['bounds'][:,1:2]-1,axis=1)
        med = np.median(np.where(s[:,:,-1]==16,(s==16).argmax(2),48))
        summary[k] = dict(J=float(j[:,i].mean()),early=float(bill[:,:,:24,i].mean()),
                          late=float(bill[:,:,24:,i].mean()),spent=float(s[:,:,-1].mean()),
                          median_last_or_48=float(med),depleted_before_return=int((before>=16).sum()),
                          reduce=down[:,i].mean(),reuse=up[:,i].mean(),
                          change_reduce=down_change[:,i].mean(),change_reuse=up_change[:,i].mean())
    return dict(modes=summary,tests=tests)


def main(root,choice,out):
    sys.path.insert(0,str(root))
    import life21 as m
    ds = m.source(choice)
    w = {k[6:]:v for k,v in m.load(root/'results/models.npz').items() if k.startswith('final_')}
    h = {}
    for key,value in ds.arrays(ds.H20,'models').items():
        name,p = key.rsplit('_',1)
        h.setdefault(name,{})[p] = value
    out.mkdir(exist_ok=False)
    report = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,base,lo,hi in [('test',211301,4,11),('confirm',211401,2,7)]:
            args = [(ds.H20,s,i) for s in range(base,base+4) for i in range(32)]
            raw = ds.diagnosis.prev.stack(list(pool.map(m.generate,args,chunksize=2)))
            d = m.assemble(ds.diagnosis,h,raw,base,lo,hi)
            for k,values in zip(('route','action','J'),zip(*(path(m,d,w,mode) for mode in MODES))):
                d[k] = np.stack(values,axis=-1)
            for mode in ('full','clock'):
                reference = m.play(d,w,mode,base+15)
                for k in ('route','action','J'):
                    np.testing.assert_array_equal(reference[k],d[k][...,MODES.index(mode)])
            d['modes'] = np.array(MODES)
            np.savez_compressed(out/(name+'.npz'),**d)
            report[name] = summarize(d)
            print(name,'128 families, 3 matched worlds, 5 policies, full and clock replayed',flush=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(*[Path(p).resolve() for p in sys.argv[1:]])
