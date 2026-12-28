"""26R. Two randomized logs with exactly one realized future per record."""
import sys
import hashlib
from pathlib import Path
import numpy as np
from world import (ROOT, POOL, source, sha, parent, init, grad, output, Adam,
                   draw, TRAIN, steps, success, pref, EDIT, COST, save, read, same)
from agent import features
from study import exam
from metrics import score, summarize

def log(seed, a, b, editor=None, n=65536):
    rng = np.random.default_rng(seed)
    mode, fault, slot, route = [rng.integers(x, size=n, dtype='i1') for x in (4,5,5,3)]
    hit = fault == slot
    internal = hit & (mode == 0)
    data = draw(rng, (n,13), TRAIN)
    amp = data['amp']
    command = steps(a, b, amp, data['noise'], slot[:, None])
    noise = rng.integers(10, size=amp.shape, dtype='i1') == 0
    history = hit & (mode != 3)
    check = internal | (hit & (mode == 1) & (route == 0))
    rev = np.repeat(np.stack((history, check), 1), [4,5], 1)
    fail = (~success(amp[:,:9], command[:,:9], rev)) ^ noise[:,:9]
    fail[route == 2,4:] = False
    h, t = fail[:,:4].mean(1), fail[:,4:].mean(1)
    if editor is None:
        write = rng.integers(2, size=n, dtype='i1').astype(bool)
    else:
        write = (route != 2) & (advantage(editor, h, route, t) > 0)
    # No counterfactual reward. Only the deployed state produces future outputs.
    reverse = (internal ^ write)[:,None]
    reward = success(amp[:,9:], command[:,9:], reverse) ^ noise[:,9:]
    # Exact learner inputs and decisions. Raw tasks/noise replay from the seed.
    tape = np.packbits(np.c_[fail, write, reward], axis=1)
    return dict(mode=mode, fault=fault, slot=slot, route=route, tape=tape)

def design(h, r, t, write):
    return np.column_stack((features(h,r,t), write))

def advantage(editor, h, r, t):
    x = design(h,r,t,np.ones(len(h)))
    change = output(editor,x)
    x[:,-1] = 0.
    return change - output(editor,x) - EDIT

def regress(seed, d, first):
    bits = np.unpackbits(d['tape'], axis=1)
    h, t = bits[:,:4].mean(1), bits[:,4:9].mean(1)
    write, y = bits[:,9], bits[:,10:14].mean(1)
    if first:
        x = design(h, d['route'], t, write)
    else:
        x = features(h, d['route'])
        y -= EDIT*write
    # Sufficient statistics for exact full-batch MSE, including within-cell variance.
    x, j, count = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    total = np.bincount(j.ravel(), weights=y)
    squares = y @ y
    net = init(np.random.default_rng(seed), x.shape[1], 24)
    opt = Adam()
    losses = []
    for k in range(3000):
        pred = output(net,x)
        loss = (squares + pred @ (pred*count-2*total))/len(y)
        losses.append(loss)
        g,_ = grad(net,x,(pred*count-total)/len(y))
        opt.step(net,g,.012 if k<2500 else .002)
    return net, np.array(losses)

def choose(editor, selector, h):
    n = len(h)
    history = h.ravel()
    skip = np.full(len(history),2)
    baseline = output(selector,features(history,skip))
    diff = [output(selector,features(history,np.full_like(skip,r)))-baseline-COST
            for r in range(2)]
    direct = advantage(editor,history,skip,np.zeros_like(history))
    values = np.c_[np.stack(diff,1).reshape(n,10),direct.reshape(n,5),np.zeros(n)]
    return values.argmax(1).astype('i1'), values

def apply(editor, h, plan, offers):
    i = np.arange(len(h))
    slot = np.where(plan<10,plan//2,plan-10).clip(max=4)
    r = np.where(plan<10,plan%2,2)
    t = np.where(r==2,0.,offers[i,slot,r.clip(max=1)])
    utility = advantage(editor,h[i,slot],r,t)
    loc = np.where((plan!=15)&(utility>0),slot,5)
    return loc.astype('i1'), t, utility

def original(info):
    return ROOT/f"artifacts/loop_{info['seed']}.zip"

def archive(info):
    return ROOT/f"artifacts/single_{info['seed']+50000}.zip"

def extract(d, name):
    return {k:d[name+'_'+k] for k in ('w','a','b','v')}

def run(info, op):
    seed = info['seed'] + 50000
    a,b = parent(info)
    e = log(seed+101,a,b)
    editor,le = regress(seed+102,e,True)
    q = log(seed+103,a,b,editor)
    selector,lq = regress(seed+104,q,False)
    d = exam(seed,a,b,editor,selector,choose,apply)
    d.update(**pref('e',e),**pref('q',q),**pref('editor',editor),
             **pref('selector',selector),e_loss=le,q_loss=lq)
    _,old = read(original(info))
    frozen = exam(seed,a,b,extract(old,'editor'),extract(old,'selector'))
    for key in ('history','offers','fault','draw','amp','step','mixnoise','mixed','perm'):
        assert np.array_equal(frozen[key],d[key])
    for key in ('active_plan','active_loc','skip_loc','schedule_loc'):
        d['frozen_'+key] = frozen[key]
    digest = hashlib.sha256()
    for model in (editor,selector):
        for _,w in sorted(model.items()):
            digest.update(w.tobytes())
    meta = dict(info,seed=seed,source26=info['seed'],weights=digest.hexdigest(),
                parent_sha=sha(source(info)),frozen_sha=sha(original(info)),schema=2)
    path = archive(info)
    if op=='fit':
        save(path,meta,d)
    saved,arrays = read(path)
    assert saved == meta
    same(d,arrays)
    print(seed,op,'OK',meta['weights'],sha(path),flush=True)

def evaluate(dest):
    rows = []
    for info in POOL:
        meta,d = read(archive(info))
        _,old = read(original(info))
        frozen = exam(meta['seed'],d['code'],d['decoder'],extract(old,'editor'),extract(old,'selector'))
        for key in ('active_plan','active_loc','skip_loc','schedule_loc'):
            assert np.array_equal(frozen[key],d['frozen_'+key])
        result, ref = score(d), score(frozen)
        rec = dict(info,seed=meta['seed'],**result)
        for k in ('active_I_full','active_W_edit','active_T_edit','active_N_edit',
                  'active_N_paid','gain_skip','gain_schedule','pass'):
            rec['frozen_'+k] = ref[k]
            rec['difference_'+('passed' if k=='pass' else k)] = result[k]-ref[k]
        rows.append(rec)
        print(meta['seed'],result['pass'],ref['pass'],result['active_I_full'],result['active_N_paid'])
    summarize(rows,dest,'single_')

if __name__=='__main__':
    op = sys.argv[1]
    if op=='score':
        evaluate(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
    elif op in ('fit','verify'):
        run(POOL[int(sys.argv[2])],op)
    else:
        raise ValueError(op)
