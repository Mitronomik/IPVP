"""Paired recovery and restart at fixed, externally paid observations."""
import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
THIRTEEN = ROOT/'D-temporal-13-20261230'
if not THIRTEEN.exists():
    THIRTEEN = ROOT/'time13'
sys.path.insert(0,str(THIRTEEN))
import time13 as src

prev,ten = src.prev,src.ten
WORLDS = src.WORLDS
MODES = ('return_stable','return_switch','noise_stable','noise_switch')
POLICIES = ('net','w4','w12','w32','rule','shift','one4','one12','one32')
MAIN = ('keep_32_vs_4','keep_32_vs_12','keep_net_vs_4','keep_net_vs_12',
        'resume','specificity','sequence')
PRACTICAL = tuple('all_vs_'+p for p in POLICIES[1:6])+('switch_vs_w32',)
N,T = 96,224
SEEDS = src.SEEDS
OFFSETS = (400100,500100)
# 1201301 + 400100 = 1601401, 1201301 + 500100 = 1701401.


def stimuli(d):
    t = np.arange(T)
    disturbance = (t>=d['S'][:,None]) & (t<d['F'][:,None])
    past = np.arange(4)[:,None,None]<2
    new = (np.arange(4)[:,None,None]%2==1)&(t>=d['G'][:,None])
    role = d['start'][:,None]^((disturbance&past)|new)
    a,b = [np.where(disturbance & ~past,d[k][2],d[k][:,None]) for k in ('A','B')]
    tips = np.stack((np.where(role==0,a,b),np.where(role==0,b,a)))
    return role,tips


def shift(length):
    return np.roll(length.reshape(-1,8),4,axis=1).reshape(length.shape)


@torch.no_grad()
def step(net,buf,tie):
    n = len(tie)
    toss = np.tile(tie,12)
    x,rec = ten.inputs(buf[0],toss)
    pred = ten.symmetric(net,torch.from_numpy(x))
    assert torch.isfinite(pred).all()
    idx = pred.argmax(1).numpy()
    width = ten.WIDTHS[idx]
    length = np.stack((width,*[np.full_like(idx,k) for k in ten.WIDTHS],
                       prev.rule(buf[4]),shift(width)))
    totals = np.take_along_axis(buf[:,:,::-1].cumsum(axis=-1),(length-1)[...,None],axis=-1)[...,0]
    own = np.where(totals==0,toss,totals<0).astype(np.int8)
    np.testing.assert_array_equal(own[0],rec[np.arange(len(idx)),idx])
    return np.vstack((own,rec.T)).reshape(9,3,4,n),width.reshape(3,4,n)


def evaluate(d,net):
    d['G'] = d['F']+32
    assert (d['G']+48<=T).all()
    _,tips = stimuli(d)
    pay = d['buy']
    hits = tips==d['phase']
    for part in (pay,~pay):
        assert np.all(part.reshape(6,16,T).sum(1)==8)
        assert np.all((hits&part).reshape(2,3,4,6,16,T).sum(-2)==6)
    buf = np.zeros((6,12*N,32),np.int8)
    act = np.full((3,4,9,N,T),-1,np.int8)
    sizes = np.zeros((3,4,N,T),np.int8)
    split = np.zeros((3,4,4,N),bool)
    for t in range(T):
        j = np.flatnonzero(pay[:,t])
        index = (j+N*np.arange(12)[:,None]).ravel()
        history = buf[:,index]
        a,w = step(net,history,d['coin'][j,t])
        act[...,t][...,j] = a.transpose(1,2,0,3)
        sizes[...,t][...,j] = w
        ok = np.where(a[:6]==0,hits[0,...,t][...,j],hits[1,...,t][...,j])
        own = history[0].reshape(3,4,len(j),32)
        for i in range(4):
            for k in range(i+1,4):
                same = ~split[:,i,k][:,j]
                assert np.array_equal(own[:,i][same],own[:,k][same])
                assert np.array_equal(a[0,:,i][same],a[0,:,k][same])
                assert np.array_equal(w[:,i][same],w[:,k][same])
                split[:,i,k][:,j] |= ok[0,:,i]!=ok[0,:,k]
        obs = ten.evidence(a[:6],d['confidence'][j,t]<.75,ok)
        buf[:,index,:-1] = buf[:,index,1:]
        buf[:,index,-1] = obs.reshape(6,-1)
    assert np.isin(act,[-1,0,1]).all() and np.all((act!=-1)==pay)
    assert np.isin(sizes,[0,4,12,32]).all() and np.all((sizes!=0)==pay)
    for v in (act,sizes):
        for i in (0,2):
            prefix = np.arange(T)<=d['G'][:,None]
            np.testing.assert_array_equal(v[:,i][...,prefix],v[:,i+1][...,prefix])
    d.update(action=act,width=sizes)


def paired(width,good,addr,active,keep,restart):
    # Both terms are properties of a single history. Feedback stays unchanged.
    short = np.where(width==4,good[6],good[7])
    holding = active & keep & (width==32)
    changing = active & restart & (width!=32)
    first = holding & good[8] & ~good[6] & ~good[7]
    second = changing & short & ~good[8]
    seq = first.any(1)&second.any(1)
    conflict = holding & (addr[6]!=addr[8]) & (addr[7]!=addr[8])
    retry = changing & (np.where(width==4,addr[6],addr[7])!=addr[8])
    return seq,conflict.any(1)&retry.any(1)


def summarize(d,w):
    roles,tips = stimuli(d)
    paid = d['buy']
    active = paid & (d['confidence']<.75)
    lag = np.arange(T)-d['G'][:,None]
    keep = (lag>=-32)&(lag<0)
    restart = (lag>=0)&(lag<48)
    post = keep|restart
    assert keep.sum()==N*32 and restart.sum()==N*48
    row,counts = {},dict.fromkeys(MAIN+PRACTICAL+('stable','seq_net','seq_shift','conflict_net','conflict_shift'),0)
    useful,different = np.zeros((2,N),bool)
    for i,mode in enumerate(MODES):
        action = d['action'][w,i]
        width = d['width'][w,i]
        hit = np.where(action==0,tips[0,w,i],tips[1,w,i])==d['phase']
        good = np.where(active,hit,d['L']==d['phase'])
        coin = np.where(active,.5*(tips[0,w,i]==d['phase'])+.5*(tips[1,w,i]==d['phase']),d['L']==d['phase'])
        row['coin_'+mode] = (good[0]-coin).mean()
        row['A_'+mode] = (action[0,paid]==roles[i,paid]).mean()
        def delta(a,b,mask):
            return int(good[a,mask].sum())-int(good[b,mask].sum())
        for j in range(1,6):
            counts['all_vs_'+POLICIES[j]] += delta(0,j,post)
        if i%2==0:
            counts['stable'] += delta(0,8,restart)
            continue
        for j,L in [(6,4),(7,12)]:
            counts[f'keep_32_vs_{L}'] += delta(8,j,keep)
            counts[f'keep_net_vs_{L}'] += delta(0,j,keep)
        counts['resume'] += delta(0,8,restart)
        counts['switch_vs_w32'] += delta(0,3,restart)
        other = np.zeros_like(width)
        other.T[paid.T] = shift(width.T[paid.T])
        net,cn = paired(width,good,action,active,keep,restart)
        sh,cs = paired(other,good,action,active,keep,restart)
        counts['seq_net'] += int(net.sum())
        counts['seq_shift'] += int(sh.sum())
        counts['conflict_net'] += int(cn.sum())
        counts['conflict_shift'] += int(cs.sum())
        useful |= net
        different |= net!=sh
    counts['specificity'] = counts['resume']-counts['stable']
    counts['sequence'] = counts['seq_net']-counts['seq_shift']
    counts.update(useful=int(useful.sum()),different=int(different.sum()))
    return row,counts


def line(seed,w,records):
    row = dict(seed=seed,world=w)
    for key in records[0][0]:
        row[key] = (records[0][0][key]+records[1][0][key])/2
    for key in records[0][1]:
        total = sum(r[1][key] for r in records)
        if key in ('useful','different'):
            row[key] = total
            continue
        n = 1
        if key.startswith('keep_'):
            n = 32
        if key in ('resume','stable','specificity','switch_vs_w32'):
            n = 48
        if key.startswith('all_vs_'):
            n = 160
        row[key] = total/(4*N*n)
    return row


def totals(lines):
    worlds = {}
    for w in WORLDS:
        x = [r for r in lines if r['world']==w]
        cov = {k:sum(r[k] for r in x) for k in ('useful','different')}
        cov['ok'] = min(cov.values())>=30
        stats = {k:prev.estimate([r[k] for r in x]) for k in x[0] if k not in ('seed','world','useful','different')}
        worlds[w] = dict(estimates=stats,coverage=cov)
    z = worlds['null']['estimates']
    clean = all(abs(z['coin_'+m]['mean'])<=.003 and .45<=z['A_'+m]['mean']<=.55 for m in MODES)
    for w in WORLDS[:2]:
        head = worlds[w]
        contrasts = prev.holm(head['estimates'],MAIN,clean)
        head.update(contrasts=contrasts,primary=head['coverage']['ok'] and all(x['passed'] for x in contrasts.values()))
    practical = prev.holm(worlds['strong']['estimates'],PRACTICAL,clean)
    ok = worlds['strong']['primary']
    return dict(worlds=worlds,null_ok=clean,primary=ok,transfer=worlds['weak']['primary'],
                practical_contrasts=practical,practical=ok and all(r['passed'] for r in practical.values()))


def digest(path):
    sha = src.eight.sha(path)
    assert f'{sha}  results/{path.name}' in (path.parents[1]/'SHA256SUMS').read_text().splitlines()
    return sha


def run(folder,check=False,smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not check:
        folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,lines,inputs = [],[],[]
    for i,seed in enumerate(SEEDS[:2] if smoke else SEEDS):
        gate_id = src.prior.SEEDS[i]
        gate_path = src.old.PREV/'results'/f'weights_{gate_id}.npz'
        sel_path = THIRTEEN/'results'/f'line_{seed}.npz'
        gh,sh = digest(gate_path),digest(sel_path)
        with np.load(gate_path,allow_pickle=False) as archive:
            gate = src.prior.restore(archive,'agent')
        net = ten.network()
        with np.load(sel_path,allow_pickle=False) as archive:
            net.load_state_dict({k:torch.from_numpy(archive['train_'+k]) for k in net.state_dict()})
        net.requires_grad_(False).eval()
        records,blocks = [],{w:[] for w in WORLDS}
        for offset in OFFSETS:
            block = seed+offset+(2000000 if smoke else 0)
            d = prev.events(block,gate)
            evaluate(d,net)
            inputs.append(dict(seed=seed,block=block,gate=gate_id,gate_sha256=gh,
                               selector_sha256=sh,events=src.old.digest(d)))
            records.append(d)
            for w,name in enumerate(WORLDS):
                z,counts = summarize(d,w)
                blocks[name].append((z,counts))
                rows.append(dict(seed=seed,block=block,world=name,**z,**counts))
        lines.extend(line(seed,w,blocks[w]) for w in WORLDS)
        src.ten.archive(folder/f'line_{seed}.npz',{k:np.stack([b[k] for b in records]) for k in records[0]},check)
        print(seed,'verified' if check else 'complete',flush=True)
    for name,data in [('inputs',inputs),('lines',lines),('blocks',rows)]:
        src.nine.write_table(folder/(name+'.csv'),data,check)
    summary = totals(lines)
    versions = dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                    scipy=scipy.__version__,threads=torch.get_num_threads(),machine=platform.machine(),
                    seeds=SEEDS[:2] if smoke else SEEDS,smoke=smoke,time13_sha256=src.eight.sha(THIRTEEN/'time13.py'),
                    time12_sha256=src.eight.sha(src.TWELVE/'time12.py'),policies=POLICIES,modes=MODES,worlds=WORLDS)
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
