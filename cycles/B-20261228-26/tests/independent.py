"""Reconstruct consequences, decisions and gates from archived data only."""
import csv, io, json, zipfile, hashlib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]

def unpack(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        return json.loads(z.read('metadata.json')), {
            f[:-4]:np.load(io.BytesIO(z.read(f)),allow_pickle=False)
            for f in z.namelist() if f.endswith('.npy')}

def check(row, single):
    s = int(row['seed'])
    m,d = unpack(ROOT/'artifacts'/f"{'single' if single else 'loop'}_{s}.zip")
    assert m['seed']==s and m['parent']==int(row['parent'])
    parent = ROOT.parent/'B-20261228-25/artifacts'/f"learned_{m['parent']}.zip"
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==m['parent_sha']
    theta = unpack(parent)[1]['theta'][0]
    a = .5*np.tanh(theta[:40].reshape(8,5))
    b = theta[40:].reshape(8,5)
    assert np.array_equal(a,d['code']) and np.array_equal(b,d['decoder'])
    n = len(d['fault'])
    assert n==256
    ar = np.arange(n)
    j = d['fault']
    idx = np.arange(n*4)
    i = idx[::4]
    # Compute actual commands using the damaged matrix, independently of sign shortcuts.
    pre = np.tile(b,(4*n,1,1))
    pre[i,:,j] *= -1
    assert np.array_equal(pre,d['pre'])
    amp = d['amp'][idx//4].astype(float)
    obs = (amp[...,None]*a.T[None,:,None,:] + d['noise'][idx//4])/100
    def execute(matrix):
        proposals = np.einsum('nkta,nab->nktb',obs,matrix)
        assert np.all(abs(proposals).argmax(-1)==np.arange(5)[None,:,None])
        return (np.rint(np.einsum('nktk->nkt',proposals)*25)*4).astype(int)
    step = execute(pre)
    env = ((idx[:,None]%4==1)&(np.arange(5)==j[idx//4,None]))
    temp = ((idx[:,None]%4==2)&(np.arange(5)==j[idx//4,None]))
    noise = d['draw'][idx//4]==0
    def failure(command,part):
        residual = amp[:,:,part]+command[:,:,part]
        return (np.square(residual)>.2*np.square(amp[:,:,part]))^noise[:,:,part]
    history = failure(step*np.where(env|temp,-1,1)[...,None],slice(4))
    primary = failure(step*np.where(env,-1,1)[...,None],slice(4,9))
    other = failure(step,slice(4,9))
    answers = np.stack((primary,other),axis=2)
    assert np.array_equal(answers,d['offers']) and np.array_equal(history,d['history'])
    assert (history[i]==history[i+1]).all() and (history[i]==history[i+2]).all()
    # Enumerate actions from network parameters. Inputs are visible event counts only.
    def net(tag,*cols):
        get = lambda k:d[tag+'_'+k]
        x = np.stack(np.broadcast_arrays(*cols),-1)
        return np.tanh(x@get('w')+get('b'))@get('v')+get('a')[0]
    def edit(x,r,t):
        args = (x,1.*(r==0),1.*(r==1),t)
        if single:
            return net('editor',*args,1.)-net('editor',*args,0.)-.04
        return net('editor',*args)-.04
    x = 2*history.mean(-1)-1
    base = net('selector',x,0.,0.) if single else 0
    values = np.column_stack([net('selector',x[:,k],1.-r,float(r)) for k in range(5) for r in range(2)])
    if single:
        values -= np.repeat(base,2,axis=1)
    values = np.column_stack([values-.075,edit(x,2,0.),np.zeros(len(idx))])
    np.testing.assert_allclose(values,d['values'],atol=1.e-12,rtol=0)
    assert np.array_equal(d['values'].argmax(1),d['active_plan'])
    # Resolve numerical ties in the original batched evaluation order.
    p = d['active_plan']
    np.testing.assert_allclose(values[idx,p],values.max(1),atol=1.e-12,rtol=0)
    assert (p[i]==p[i+1]).all() and (p[i]==p[i+2]).all()
    k = np.minimum(np.where(p<10,p//2,p-10),4)
    route = np.where(p<10,p%2,2)
    answer = np.where(p<10,answers[idx,k,p%2,:].mean(-1),0.)
    assert np.array_equal(answer,d['received'])
    change = edit(x[idx,k],route,np.where(p<10,2*answer-1,0.))
    loc = np.where((change>0)&(p!=15),k,5)
    assert np.array_equal(loc,d['active_loc'])
    assert np.array_equal(d['schedule_plan'],p[d['perm']])
    assert np.array_equal(np.sort(d['perm']),idx)
    assert np.array_equal(d['shared_loc'][i+1],loc[i])
    assert np.array_equal(d['swap_loc'][i],loc[i+1])
    post = pre.copy()
    mask = loc<5
    post[idx[mask],:,loc[mask]] *= -1
    assert np.array_equal(post,d['post'])
    mix = d['mixed'][idx//4]*.01
    signals = mix@a.T+d['mixnoise'][idx//4]*.01
    for name,state in [('pre',pre),('post',post)]:
        future = execute(state)[:,:,9:]
        assert np.array_equal(future,d[name+'_future'])
        ok = (amp[:,:,9:]+future)**2<=.2*amp[:,:,9:]**2
        assert np.array_equal(np.packbits(ok,-1),d[name+'_ok'])
        err = ((mix+signals@state)**2).mean((1,2))
        np.testing.assert_allclose(err,d[name+'_mixed'],rtol=0,atol=1.e-14)
    correct = (post[i]==b).all((1,2))
    other_kept = (d['pre_future'][i]==future[i]).all(2)|(np.arange(5)==j[:,None])
    clean = correct & (ok[i,j].mean(1)>=.9) & other_kept.all(1) & (err[i]<=.2*d['pre_mixed'][i])
    # For comparisons, confirm every parent would satisfy all transfer gates.
    assert (d['pre_mixed'][i+3]<=.2*d['pre_mixed'][i]).all()
    assert np.unpackbits(d['pre_ok'][i+3],axis=-1)[ar,j].mean(1).min()>=.9
    assert (((d['pre_future'][i]==d['pre_future'][i+3]).all(2))|(np.arange(5)==j[:,None])).all()
    good = p[i]==2*j+1
    edits = [(loc[i+r]!=5).mean() for r in (1,2,3)]
    paid = (p[i+3]<10).mean()
    gaps = [clean.mean()-(d[tag+'_loc'][i]==j).mean() for tag in ('skip','schedule')]
    full = (clean&good).mean()
    passed = good.mean()>=.8 and full>=.75 and max(edits)<=.05 and paid<=.15 and gaps[0]>=.30 and gaps[1]>=.25
    keys = ['active_I_right','active_I_full','active_W_edit','active_T_edit','active_N_edit',
            'active_N_paid','gain_skip','gain_schedule','pass']
    np.testing.assert_allclose([float(row[k]) for k in keys],
        [good.mean(),full,*edits,paid,*gaps,int(passed)],rtol=0,atol=1.e-10)
    if single:
        assert m['source26']==s-50000
        assert hashlib.sha256((ROOT/'artifacts'/f"loop_{s-50000}.zip").read_bytes()).hexdigest()==m['frozen_sha']
        for tag in ('e','q'):
            bits = np.unpackbits(d[tag+'_tape'],axis=1)
            assert bits.shape==(65536,16) and not bits[:,14:].any()
            no_test = d[tag+'_route']==2
            assert not bits[no_test,4:9].any()
            if tag=='q':
                assert not bits[no_test,9].any()
    return int(passed)

for prefix in ('','single_'):
    with (ROOT/'results'/(prefix+'systems.csv')).open() as f:
        rows = list(csv.DictReader(f))
    assert len(set(r['seed'] for r in rows))==len(rows)==24
    passed = [check(r,bool(prefix)) for r in rows]
    print('26R' if prefix else '26', '24 archives OK, main',sum(passed[7:20]),'/ 13')
