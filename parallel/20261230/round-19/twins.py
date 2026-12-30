"""Additional fresh twin comparison of own and borrowed internal graph."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np


def models(root):
    with np.load(root/'results/models.npz',allow_pickle=False) as data:
        def select(p):
            return {k[len(p):]:data[k] for k in data.files if k.startswith(p)}
        return dict(full=[select('full_'+str(i)+'_') for i in range(3)]),select('motion_full_')


def one(inputs):
    import life19 as m
    ids,prior,head = inputs
    e = m.Env(ids)
    twin = m.h.d0.RNN.new(e.start.n,e.rng(0,801))
    for j in range(e.warm):
        twin.train(e.block(0,100+j,40,0),m.h.LR)
    nets = e.start,twin
    both = [m.features(e,net,0,np.zeros(8)) for net in nets]
    r = e.rng(0,711)
    p,v,g = r.uniform(-.85,.85,(4,2)),r.uniform(-.6,.6,(4,2)),r.uniform(-.8,.8,(4,2))
    cmd = np.broadcast_to(m.ACTIONS,(4,5,2))
    pos = np.broadcast_to(p[:,None],cmd.shape)
    rows = []
    for i,net in enumerate(nets):
        d0 = m.d0_step(net,pos,np.zeros(net.n),cmd)[0]
        x = np.concatenate((pos,np.zeros_like(pos),cmd,d0),axis=-1)
        forecasts = []
        for j in (i,1-i):
            f = {**both[i],'node':both[j]['node'],'edge':both[j]['edge']}
            estimates,score = m.ensemble(f,prior,'full')
            emb = m.encode(f['node'],f['edge'],prior['full'][0],'full')
            z = m.motion_inputs(x,f['world'],emb,'full')
            pred = pos+np.tanh(z @ head['a']+head['b']) @ head['c']+head['d']
            pick = np.square(pred-g[:,None]).sum(2).argmin(1)
            forecasts.append(dict(estimate=estimates[:,0],grow=int(score[1]>0),pred=pred,pick=pick))
        led = np.stack([e.deploy(net,0,False,a,12000)[2] for a in range(2)])
        rows.append(dict(weights=m.h.pack(net),ledger=led,d0=d0,**both[i],**m.stack(forecasts)))
    return dict(seeds=ids,warm=e.warm,law=e.law[0],motor=e.motor[0],cal=e.cal[0],p=p,v=v,goal=g,
                truth=e.step(0,pos,v[:,None],cmd)[0],**m.stack(rows))


def differences(d):
    z = d['ledger']
    j = (.8*z[...,0]+.2*z[...,1]+5.e-10*z[...,2]).mean(-1)
    delta = j[:,:,0]-j[:,:,1]
    error = (d['estimate'].mean(-1)-delta[:,:,None])**2
    cost = j[:,:,0,None]-delta[:,:,None]*d['grow']
    forecast = ((d['pred']-d['truth'][:,None,None])**2).sum(-1).mean((-1,-2))
    distances = ((d['truth']-d['goal'][:,:,None])**2).sum(-1)
    selected = np.take_along_axis(distances[:,None,None],d['pick'][...,None],axis=-1)[...,0].mean(-1)
    def change(q):
        return (q[:,:,1]-q[:,:,0]).mean(1)
    return {k:change(q) for k,q in zip(('growth_error','cost','movement_error','distance'),
                                      (error,cost,forecast,selected))}


def main(root,out):
    sys.path.insert(0,str(root))
    import life19 as m
    prior,head = models(root)
    out.mkdir(exist_ok=False)
    summary = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name,base in [('test',191301),('confirm',191401)]:
            jobs = [((s,i),prior,head) for s in range(base,base+4) for i in range(32)]
            d = m.stack(list(pool.map(one,jobs,chunksize=4)))
            tests = m.h.family(differences(d))
            summary[name] = dict(tests=tests,primary=tests['growth_error']['passed'],
                practical=all(t['passed'] for t in tests.values()),
                changed_growth=int((d['grow'][:,:,0]!=d['grow'][:,:,1]).sum()),
                changed_movement=int((d['pick'][:,:,0]!=d['pick'][:,:,1]).sum()))
            np.savez_compressed(out/(name+'.npz'),**d)
    m.h.write_json(out/'summary.json',summary)


if __name__=='__main__':
    main(*[Path(p).resolve() for p in sys.argv[1:]])
