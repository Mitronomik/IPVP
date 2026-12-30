"""Additional paired transfer with noisy alarm; frozen H20 weights only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import numpy as np


def models(root):
    with np.load(root/'results/models.npz',allow_pickle=False) as data:
        w = {}
        for key in data.files:
            name,p = key.rsplit('_',1)
            w.setdefault(name,{})[p] = data[key]
        return w


def panel(m,d,w,noise):
    x = dict(d,alarm=d['alarm']+noise,loss=d['loss'].copy())
    # Only the WORLD update explicitly uses the measured alarm as an offset.
    for i,n in enumerate(d['width']):
        net = m.state(n,d['start'][i])
        for t in range(4):
            z = d['check'][i,t]
            for j in range(3):
                c = d['cause'][i,j,t]
                a = m.channel(z,d['drift'][i,t],d['initial'][i,t,4:],c)
                pred = m.predict_position(net,z,c,d['target'][i,t],d['loss_gain'][i,t])
                x['loss'][i,j,t,8] = np.mean((a-(pred+x['alarm'][i,t]))**2)
    if not noise.any():
        np.testing.assert_array_equal(x['loss'],d['loss'])
    b = m.deploy(x,w)
    a = x['alarm'][:,:,None,:]
    # The healthy contribution has the same direction as C up to sign.
    v = x['contrib']
    ang = abs(a[...,0]*v[...,1]-a[...,1]*v[...,0])/np.maximum(1e-18,np.linalg.norm(v,axis=-1))
    loc = np.where(np.arange(6)<x['width'][:,None,None],ang,np.inf).argmin(-1)
    actual = b['action'][...,[0,2]]
    q = b['route'][...,0]
    cost = (np.take_along_axis(x['loss'],actual,axis=-1)+m.FEE*(actual!=0)
            +m.select(m.broad(x['tariff']),q)[...,None])
    forced = b['daction'][...,:2]
    single = (np.take_along_axis(x['loss'],forced,axis=-1)+m.FEE*(forced!=0)
              +x['tariff'][:,None,:,1,None])
    return dict(angle=loc,alarm=x['alarm'],cost=cost,forced_cost=single,dnode=b['dnode'][...,:2],
                action=actual,route=q,forced=forced,world_loss=x['loss'][...,8],
                predicted=b['prob'][...,0,:].argmax(-1))


def evaluate(d):
    mask = d['cause']==0
    def where_self(v):
        return np.take_along_axis(v,mask.argmax(axis=1,keepdims=True),axis=1)[:,0,:]
    a = where_self(d['dnode'][...,0])==d['target']
    b = where_self(d['dnode'][...,1])==d['target']
    c = d['angle']==d['target']
    def diff(x):
        return x[...,1]-x[...,0]
    values = dict(nomap_address=a.mean(1)-b.mean(1),angle_address=a.mean(1)-c.mean(1),
                  forced=where_self(diff(d['forced_cost'])).mean(1),chosen=diff(d['cost']).mean((1,2)))
    info = dict(address=[int(q.sum()) for q in (a,b,c)],accuracy=float((d['predicted']==d['cause']).mean()),
                mean_cost=d['cost'].mean((0,1,2)).tolist(),probes=int((d['route']==1).sum()))
    return info,values


def main(root,out):
    sys.path.insert(0,str(root))
    import life20 as m
    w = models(root)
    out.mkdir(exist_ok=False)
    report = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name,base in [('test',201301),('confirm',201401)]:
            m.PARTS[name]=(base,32)
            x = m.generate(pool,name)
            r = np.random.default_rng(base+5000)
            eta = .35*np.linalg.norm(x['alarm'],axis=-1,keepdims=True)*r.normal(size=x['alarm'].shape)
            rows = {k:x[k] for k in ('seeds','cause','target','width')}
            report[name]={}
            for setting,eps in [('clean',np.zeros_like(eta)),('noisy',eta)]:
                d = {**rows,**panel(m,x,w,eps)}
                info,values = evaluate(d)
                report[name][setting]=info
                if setting=='noisy':
                    tests=m.h.family(values)
                    report[name].update(tests=tests,address=tests['nomap_address']['passed'] and
                        tests['angle_address']['passed'],practical=all(t['passed'] for t in tests.values()))
                np.savez_compressed(out/(name+'-'+setting+'.npz'),**d)
    m.h.write_json(out/'summary.json',report)


if __name__=='__main__':
    main(*[Path(p).resolve() for p in sys.argv[1:]])
