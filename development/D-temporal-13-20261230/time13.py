"""D-temporal-13. New selectors, three matched continuations and single-step interventions."""
import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
TWELVE = ROOT / 'D-temporal-12-20261229'
if not TWELVE.exists():
    TWELVE = ROOT / 'time12'
sys.path.insert(0,str(TWELVE))
import time12 as prev

ten, nine, eight, old, prior = prev.ten,prev.nine,prev.eight,prev.old,prev.prior
N,T = prev.N,prev.T
WORLDS = prev.WORLDS
MODES = ('stay','return','noise')
CONTROLS = ('w4','w12','w32','rule','shift')
DONORS = tuple('from_'+m for m in MODES)
POLICIES = ('net',)+CONTROLS+DONORS
DURATIONS = prev.DURATIONS
MAIN = tuple(m+'_vs_from_'+k for m in MODES for k in MODES if k!=m)
PRACTICAL = tuple('all_vs_'+p for p in CONTROLS)+tuple(m+'_vs_w32' for m in MODES)
SEEDS = tuple(range(1201301,1201314))
OFFSETS = (200000,300000)


def sources(d):
    """Return addresses of A (mode by stream), and advice for both addresses."""
    t = np.arange(T)
    after = t>=d['S'][:,None]
    lag = t-d['F'][:,None]
    noise = (lag>=0)&(lag<16)
    role = d['start'][:,None]^np.stack((after,after&(lag<0),after))
    def tips(key):
        x = d[key]
        return np.stack((x,x,np.where(noise,x[-1],x)),axis=1)
    a,b = tips('A'),tips('B')
    at_addr = np.stack((np.where(role==0,a,b),np.where(role==0,b,a)))
    return role,at_addr


def balance(d,tips):
    assert d['buy'].shape==(N,T) and d['phase'].shape==(N,T)
    assert (d['F']==d['S']+d['d']).all() and (d['F']+76<=T).all()
    for part in (d['buy'],~d['buy']):
        assert (part.reshape(6,16,T).sum(axis=1)==8).all()
        right = (tips==d['phase'])&part
        assert (right.reshape(2,3,3,6,16,T).sum(axis=-2)==6).all()


@torch.no_grad()
def step(net,buf,tie):
    # First six rows update their distinct histories. The last three
    # read net's history only for an immediate counterfactual.
    n = len(tie)
    toss = np.tile(tie,9)
    features,rec = ten.inputs(buf[0],toss)
    pred = ten.symmetric(net,torch.from_numpy(features))
    assert torch.isfinite(pred).all()
    idx = pred.argmax(1).numpy()
    width = ten.WIDTHS[idx].reshape(3,3,n)
    shifted = np.roll(width.reshape(-1,8),4,axis=1).ravel()
    length = np.stack((width.ravel(),*[np.full_like(idx,k) for k in ten.WIDTHS],
                       prev.rule(buf[4]),shifted))
    sums = buf[:,:,::-1].cumsum(axis=-1)
    z = np.take_along_axis(sums,(length-1)[...,None],axis=-1)[...,0]
    own = np.where(z==0,toss,z<0).astype(np.int8)
    assert np.array_equal(own[0],rec[np.arange(len(idx)),idx])
    donor = np.broadcast_to(idx.reshape(3,3,1,n),(3,3,3,n)).transpose(1,0,2,3).reshape(3,-1)
    other = np.take_along_axis(rec,donor.T,axis=1).T
    return np.vstack((own,other)).reshape(9,3,3,n),width


def evaluate(d,net):
    _,tips = sources(d)
    balance(d,tips)
    hit = tips==d['phase']
    # Flatten worlds, modes and trajectories. Each trajectory has an isolated buffer.
    buf = np.zeros((6,9*N,32),np.int8)
    actions = np.full((3,3,9,N,T),-1,np.int8)
    widths = np.zeros((3,3,N,T),np.int8)
    split = np.zeros((3,3,3,N),bool)
    for t in range(T):
        j = np.flatnonzero(d['buy'][:,t])
        index = (j+N*np.arange(9)[:,None]).ravel()
        history = buf[:,index]
        act,width = step(net,history,d['coin'][j,t])
        actions[...,t][...,j] = act.transpose(1,2,0,3)
        widths[...,t][...,j] = width
        ok = np.where(act[:6]==0,hit[0,...,t][...,j],hit[1,...,t][...,j])
        own = history[0].reshape(3,3,len(j),32)
        for i,k in ((0,1),(0,2),(1,2)):
            same = ~split[:,i,k][:,j]
            assert np.array_equal(own[:,i][same],own[:,k][same])
            assert np.array_equal(act[0,:,i][same],act[0,:,k][same])
            assert np.array_equal(width[:,i][same],width[:,k][same])
            split[:,i,k][:,j] |= ok[0,:,i]!=ok[0,:,k]
        z = ten.evidence(act[:6],d['confidence'][j,t]<.75,ok)
        buf[:,index,:-1] = buf[:,index,1:]
        buf[:,index,-1] = z.reshape(6,-1)
    for i in range(3):
        assert np.array_equal(actions[:,i,0],actions[:,i,6+i])
    assert np.isin(actions,[-1,0,1]).all() and np.all((actions!=-1)==d['buy'])
    assert np.isin(widths,[0,4,12,32]).all() and np.all((widths!=0)==d['buy'])
    for a in (actions,widths):
        assert np.array_equal(a[2,0],a[2,2])
        for i in (1,2):
            prefix = np.arange(T)<=d['F'][:,None]
            assert np.array_equal(a[:,0][...,prefix],a[:,i][...,prefix])
    d.update(action=actions,width=widths)


def summarize(d):
    role,tips = sources(d)
    paid = d['buy']
    lag = np.arange(T)-d['F'][:,None]
    post = (lag>=0)&(lag<76)
    during = post & (lag<16)
    after = post & (lag>=16)
    delayed = after & (lag<28)
    rows = []
    for w,world in enumerate(WORLDS):
        for m,mode in enumerate(MODES):
            addr = d['action'][w,m]
            width = d['width'][w,m]
            left,right = tips[:,w,m]
            advice = np.where(addr==0,left,right)
            good = eight.answers(d,advice)==d['phase']
            coin = sum((eight.answers(d,q)==d['phase']).mean() for q in (left,right))/2
            row = dict(world=world, mode=mode,
                       coin=good[0].mean()-coin,
                       A=(addr[0]==role[m])[paid].mean(),
                       late=width[delayed & paid].mean())
            for tag,mask in [('post',post),('during',during),('after',after)]:
                use = mask & paid
                assert 2*use.sum()==mask.sum()
                row[tag+'_steps'] = int(mask.sum())
                row[tag+'_paid'] = int(use.sum())
                row[tag+'_width'] = width[use].mean()
                for j,p in enumerate(POLICIES):
                    key = tag+'_'+p
                    row[key] = good[j,mask].mean()
                    if j>=6:
                        selected = d['width'][w,j-6]
                        moved = addr[j]!=addr[0]
                        assert not (moved & (selected==width)).any()
                        row[key+'_length_changed'] = int(((selected!=width)&use).sum())
                        row[key+'_address_changed'] = int((moved&use).sum())
                        row[key+'_fixed'] = int((mask&good[0]&~good[j]).sum())
                        row[key+'_spoiled'] = int((mask&~good[0]&good[j]).sum())
            # Unanimity of all three recommendations in the paid part of the window.
            obs = (advice[0]==d['phase'])
            z = ten.evidence(addr[0],d['confidence']<.75,obs)
            past = np.zeros((N,32),np.int8)
            unanimous = np.zeros_like(paid)
            for t in range(T):
                j = np.flatnonzero(paid[:,t])
                _,all_addr = ten.inputs(past[j],d['coin'][j,t])
                unanimous[j,t] = (all_addr==all_addr[:,:1]).all(1)
                ten.update(past,j,z[j,t])
            row['post_unanimous'] = int((post & unanimous).sum())
            for duration in DURATIONS:
                match = post & (d['d'][:,None]==duration)
                for j,p in enumerate(POLICIES):
                    row[f'd{duration}_'+p] = good[j,match].mean()
            rows.append(row)
    return rows


def line(seed,blocks):
    assert len(blocks)==2
    table = {}
    for a,b in zip(*blocks,strict=True):
        assert (a['world'],a['mode'])==(b['world'],b['mode'])
        table[a['world'],a['mode']] = {k:(a[k]+b[k])/2 for k in a if k not in ('world','mode')}
    rows = []
    for w in WORLDS:
        row = dict(seed=seed,world=w)
        for m in MODES:
            x = table[w,m]
            row['coin_'+m] = x['coin']
            row['A_'+m] = x['A']
            row['accuracy_'+m] = x['post_net']
            for p in POLICIES[1:]:
                row[m+'_vs_'+p] = x['post_net']-x['post_'+p]
        row['stay_return_F'] = table[w,'stay']['late']-table[w,'return']['late']
        for p in CONTROLS:
            row['all_vs_'+p] = np.mean([row[m+'_vs_'+p] for m in MODES])
        rows.append(row)
    return rows


def summarize_lines(lines):
    worlds = {}
    for w in WORLDS:
        selected = [r for r in lines if r['world']==w]
        worlds[w] = dict(estimates={k:prev.estimate([s[k] for s in selected]) for k in selected[0]
                                    if k not in ('seed','world')})
    z = worlds['null']['estimates']
    clean = all(abs(z['coin_'+m]['mean'])<=.003 and .45<=z['A_'+m]['mean']<=.55 for m in MODES)
    clean = bool(clean and z['stay_return_F']['low90']>-1 and z['stay_return_F']['high90']<1)
    for w in WORLDS[:2]:
        stats = worlds[w]['estimates']
        family = prev.holm(stats,MAIN,clean)
        success = all(x['passed'] for x in family.values())
        worlds[w].update(contrasts=family,primary=success,
                         meaningful=bool(success and all(stats[k]['mean']>=.003 for k in MAIN)))
    strong = worlds['strong']
    practical = prev.holm(strong['estimates'],PRACTICAL,clean)
    return dict(worlds=worlds,null_ok=clean,primary=strong['primary'],meaningful=strong['meaningful'],
                transfer=worlds['weak']['primary'],practical_contrasts=practical,
                practical=strong['primary'] and all(x['passed'] for x in practical.values()))


def run(folder,check=False,smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not check:
        folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,lines,inputs = [],[],[]
    keys = [1299301,1299302] if smoke else SEEDS
    for i,seed in enumerate(keys):
        gate_id = prior.SEEDS[i]
        path = old.PREV/'results'/f'weights_{gate_id}.npz'
        assert f'{eight.sha(path)}  results/{path.name}' in (path.parents[1]/'SHA256SUMS').read_text().splitlines()
        with np.load(path,allow_pickle=False) as archive:
            gate = prior.restore(archive,'agent')
        net,state,origin,digest = ten.train(seed,gate,smoke)
        records,blocks = [],[]
        for offset in OFFSETS:
            block = seed+offset
            d = prev.events(block,gate)
            evaluate(d,net)
            records.append(d)
            by_world = summarize(d)
            blocks.append(by_world)
            rows.extend(dict(seed=seed,block=block,**item) for item in by_world)
            inputs.append(dict(seed=seed,school=seed+100000,block=block,gate=gate_id,
                               gate_sha256=eight.sha(path),training=origin,samples=digest,
                               events=old.digest(d)))
        lines.extend(line(seed,blocks))
        data = {k:np.stack([b[k] for b in records]) for k in records[0]}
        data.update({'train_'+k:v for k,v in state.items()})
        ten.archive(folder/f'line_{seed}.npz',data,check)
        print(seed,'verified' if check else 'complete',flush=True)
    for name,data in [('inputs',inputs),('lines',lines),('blocks',rows)]:
        nine.write_table(folder/(name+'.csv'),data,check)
    summary = summarize_lines(lines)
    versions = dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                    scipy=scipy.__version__,threads=torch.get_num_threads(),machine=platform.machine(),
                    seeds=keys,smoke=smoke,time12_sha256=eight.sha(TWELVE/'time12.py'),
                    time10_sha256=eight.sha(prev.prev.TEN/'time10.py'))
    for file,value in [('versions',versions),('summary',summary)]:
        path = folder/(file+'.json')
        text = json.dumps(value,indent=2,allow_nan=False)+'\n'
        if check:
            assert path.read_text()==text
        else:
            with path.open('x') as out:
                out.write(text)
    print({k:v for k,v in summary.items() if k not in ('worlds','practical_contrasts')})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    run(args.out,args.check,args.smoke)
