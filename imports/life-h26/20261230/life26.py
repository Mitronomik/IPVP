"""Life-H26. Frozen H25 ensemble, randomized menu, targeted information acquisition."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
import sys
import numpy as np

PANELS = dict(test=(261101,1,.96,.90,.92),confirm=(261201,2,.88,.80,.82))
MODES = 'full threshold repeat current archive alternate nohistory forced hold seed1 seed2 seed3 closed h25'.split()
PAIR_PRICE = .004


def source(folder):
    for name,digest in [('life25.py','2f933d07a346e129d2a4d1e45ae82a3099fc7a8c06aedeb37a0b0675b06bc831'),
                        ('results/models.npz','13edc5f4e3886c1e81ee66585293e9f99e4c60f625130d9c04db6ab0ba5806eb')]:
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Different H25 source: '+name)
    sys.path.insert(0,str(folder))
    import life25 as x
    with np.load(folder/'results/models.npz',allow_pickle=False) as z:
        nets = [{k[3:]:z[k] for k in z.files if k.startswith(f'm{i}_')} for i in range(3)]
    return x,nets


def permutation(n,seed):
    a = np.random.default_rng(seed+26000).random((n,1,8,3)).argsort(-1)
    return np.broadcast_to(a,(n,12,8,3))


def select(x,mode,joint,base,missing,t,m,s):
    # Integral of the minimum of the two unnormalized posterior masses.
    margin = joint.sum(3)
    penalty = np.minimum(margin[:,:,1],margin[:,:,3]).sum(-1)
    scores = base if mode=='h25' else base+PAIR_PRICE*penalty
    if mode=='closed':
        scores = np.where(np.arange(3)==missing[:,None],np.inf,scores)
    return x.select(mode,scores,t,m,s),scores


def respond(x,q,reply,names,loc,s,active,joint,risk,mode):
    n = len(s)
    idx = np.arange(n)
    offered = np.column_stack((names[:,0],s,reply))
    physical = x.candidate(loc[:,None],offered)
    code = (names==reply[:,None]).argmax(1)
    p = joint[idx,q,:,:,code]
    p = p/p.sum((1,2),keepdims=True)
    after = p.sum(2)
    state = p.sum(1)
    expected = (risk*state[:,:,None]).sum(1)
    menu = (offered[:,:,None]==names[:,None,:]).argmax(2)
    cost = np.column_stack((np.zeros(n),np.take_along_axis(expected,menu,axis=1)))
    if mode=='forced':
        cost[:,0] = np.inf
    route = cost.argmin(1) if mode!='hold' else np.zeros(n,int)
    action = np.column_stack((active,physical))[idx,route]
    return action,route,after,np.take_along_axis(state,names.argsort(1),axis=1)


def play(x,d,missing,mode,models):
    n = len(d['width'])
    idx = np.arange(n)
    nets = [models[int(mode[-1])-1]] if mode.startswith('seed') else models
    hidden = np.zeros((len(nets),n,x.H))
    history = np.zeros((n,12))
    active = np.zeros(n,int)
    rows = []
    for t in range(x.T):
        if mode=='nohistory':
            hidden.fill(0.)
            history.fill(0.)
        m,s,loc = (d[k][:,t] for k in ('cue','sensor','loc'))
        names = x.mapping(m,s)
        body = x.body(d['alarm'][:,t],d['sigma'][:,t],d['width'],loc,active)
        hidden,joint,values = x.infer(nets,hidden,np.column_stack((m==s,history)),body)
        base,risk = x.options(joint,values,names,active,loc,s)
        q,scores = select(x,mode,joint,base,missing[:,t],t,m,s)
        reply = d['answer'][idx,t,q]
        args = names,loc,s,active,joint,risk,mode
        action,route,post,state = respond(x,q,reply,*args)
        mse = d['loss'][idx,t,action]
        J = mse+x.PRICE+x.SWITCH*(action!=active)
        history = x.feedback(q,m,s,reply,route,action,active,mse)
        row = dict(check=q,route=route,action=action,J=J,verdict=post.argmax(1),posterior=post)
        # Shadow evaluations after commitment, with no writes to the trajectory.
        if mode=='full':
            forks = [respond(x,np.full(n,j),d['answer'][:,t,j],*args) for j in range(3)]
            costs = [d['loss'][idx,t,a]+x.PRICE+x.SWITCH*(a!=active) for a,*_ in forks]
            fp = np.stack([r[2] for r in forks],1)
            row.update(pre=joint.sum((3,4)).mean(1),post=post,state=state,scores=scores,
                       fork_J=np.stack(costs,1),fork_post=fp,fork_verdict=fp.argmax(2))
        rows.append(row)
        active = action
    return {k:np.stack([r[k] for r in rows],1) for k in rows[0]}


def examine(x,d,models,seed):
    n = len(d['width'])
    menu = permutation(n,seed)
    d.update(offers=menu[...,:2],missing=menu[...,2],modes=np.array(MODES),worlds=np.array(x.WORLDS))
    data = x.flat(d)
    common = ('check','route','action','J','verdict','posterior')
    for mode in MODES:
        path = play(x,data,d['missing'].reshape(-1,8),mode,models)
        for k,r in path.items():
            shape = (n,12)+r.shape[1:]
            if k in common:
                if mode=='full':
                    d[k] = np.empty(shape+(len(MODES),),r.dtype)
                d[k][...,MODES.index(mode)] = r.reshape(shape)
            else:
                d[k] = r.reshape(shape)


def analyze(m,d,start):
    selected = [2,3,6,7]
    truth = d['fault'][:,selected]
    eligible = (np.arange(8)>=start)&(np.arange(8)!=5)
    err = d['posterior'][:,selected]-np.eye(4)[truth][...,None]
    brier = (err**2).sum(3)[:,:,eligible].mean((1,2))
    acc = (d['verdict'][:,selected]==truth[...,None])[:,:,eligible].mean((1,2))
    by = d['J'].mean((1,2))
    diff = {}
    for j in (12,13):
        diff['acc_'+MODES[j]] = acc[:,0]-acc[:,j]
        diff['brier_'+MODES[j]] = brier[:,j]-brier[:,0]
    diff.update({'J_'+MODES[j]:by[:,j]-by[:,0] for j in (12,13,1,3,5)})
    tests = m.h.family(diff)
    primary = all(r['passed'] for k,r in tests.items() if not k.startswith('J_'))
    wins = int((by[:,9:12].mean(0)<by[:,12].mean()).sum())
    def table(v):
        return dict(zip(MODES,v.mean(0).tolist(),strict=True))
    return dict(primary=primary,practical=all(r['passed'] for r in tests.values()) and wins>=2,
                tests=tests,seed_wins=wins,Brier=table(brier),accuracy=table(acc),J=table(by),
                outside=table((d['check']==d['missing'][...,None]).mean((1,2))),
                hold=table((d['route']==0).mean((1,2))))


def main(choice,past,prior,folder,out):
    x,models = source(folder)
    ctx = x.setup(choice,past,prior)
    ds = ctx[2]
    out.mkdir(exist_ok=False)
    shutil.copyfile(folder/'results/models.npz',out/'models.npz')
    seen = {v.tobytes() for v in ds.arrays(ds.H20,'diagnosis-raw')['start']}
    assert len(seen)==640
    for part in PANELS:
        with np.load(folder/'results'/(part+'-physical.npz'),allow_pickle=False) as prev:
            seen.update(v.tobytes() for v in prev['start'])
    assert len(seen)==896
    report = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for part,params in PANELS.items():
            items = [(ds.H20,s,i,None) for s in range(params[0],params[0]+4) for i in range(32)]
            raw,d = x.simulate(ctx,pool,items,params)
            before = len(seen)
            seen.update(row.tobytes() for row in raw['start'])
            assert len(seen)==before+128
            examine(x,d,models,params[0])
            report[part] = analyze(ds.diagnosis,d,params[1])
            np.savez_compressed(out/(part+'.npz'),**d)
            np.savez_compressed(out/(part+'-physical.npz'),
                  **{k:raw[k] for k in ('start','initial','loss_gain','drift','contrib','reading','effect','delayed','loss')})
            print(part,'128 x 12 x 8 x 14 decisions, practical',report[part]['practical'],flush=True)
    report['passed'] = all(r['practical'] for r in report.values())
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=6 or not __debug__:
        raise SystemExit('python3 -B life26.py CHOICE_DIR LIFE21_DIR LIFE22_DIR LIFE25_DIR NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
