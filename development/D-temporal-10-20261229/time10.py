"""D-temporal-10. Learn which horizon to read from past paid feedback."""
import argparse
import json
from pathlib import Path
import platform
import sys
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
NINE = ROOT/'D-temporal-09-20261229'
if not NINE.exists():
    NINE = ROOT/'time9'
sys.path.insert(0,str(NINE))
import time9 as nine

eight, prior, old = nine.prev, nine.prior, nine.old
WORLDS, MODES, T = nine.WORLDS, nine.MODES, nine.T
POLICIES = ('net','w4','w12','w32','shift','full')
SEEDS = tuple(range(901001,901014))
WIDTHS = np.array([4,12,32],dtype='int8')
SCALE = np.sqrt(3*np.array([4]*8+[4,12,32],float))


def evidence(addr,low,correct):
    return ((1-2*addr)*(2*low-1)*(4*correct-3)).astype(np.int8)


def inputs(buf,tie):
    """Oldest first. Zero padding. No outcomes of the current event."""
    blocks = buf.reshape(-1,8,4).sum(axis=2)
    totals = np.column_stack([blocks[:,-(k//4):].sum(1) for k in WIDTHS])
    addr = np.where(totals==0,tie[:,None],totals<0).astype(np.int8)
    x = np.column_stack((np.column_stack((blocks,totals))/SCALE,1-2*addr))
    return x.astype(np.float32),addr


def update(buf,index,z):
    buf[index,:-1] = buf[index,1:]
    buf[index,-1] = z


def network():
    return nn.Sequential(nn.Linear(14,24),nn.Tanh(),nn.Linear(24,12),
                         nn.Tanh(),nn.Linear(12,3))


def symmetric(net,x):
    a,b = net(torch.cat([x,-x])).chunk(2)
    return (a+b)*.5


def training_trace(seed,gate,n):
    # Exogenous logged policy, one paid source per event. Drop unobserved values.
    d = nine.worlds(seed,gate,n)
    role = nine.roles(d)
    addr = d['coin']
    obs = np.where(addr==role,d['A'][:2,None],d['B'][:2,None])
    z = evidence(addr,d['confidence']<.75,obs==d['phase'])
    trace = dict(z=np.where(d['buy'],z,0).astype('int8'),
                 tie=prior.rng(seed,450).integers(2,size=(n,T),dtype=np.int8),
                 coin=addr)
    return trace,old.digest(d)


def samples(trace):
    n = len(trace['tie'])
    z = trace['z']
    paid = z[0,0]!=0
    assert np.all((z!=0)==paid)
    buf = np.zeros((6*n,32),np.int8)
    rows,targets = [],[]
    for t in range(T):
        j = np.flatnonzero(paid[:,t])
        index = (j+n*np.arange(6)[:,None]).ravel()
        x,rec = inputs(buf[index],np.tile(trace['tie'][j,t],6))
        obs = z[:,:,j,t].ravel()
        rows.append(x)
        targets.append((1-2*rec)*obs[:,None])
        update(buf,index,obs)
    return np.vstack(rows),np.vstack(targets).astype('float32')/3


def train(seed,gate,smoke=False):
    school = seed+100000
    trace,origin = training_trace(school,gate,32 if smoke else 384)
    x,y = samples(trace)
    batches = prior.rng(school,451).integers(len(x),size=(10 if smoke else 1500,512))
    digest = old.digest(dict(x=x,y=y,batches=batches))
    torch.manual_seed(school)
    net = network()
    optimizer = torch.optim.Adam(net.parameters(),lr=.003)
    x,y = torch.from_numpy(x),torch.from_numpy(y)
    loss = np.empty(len(batches),dtype='float32')
    for i,ids in enumerate(batches):
        f = nn.functional.mse_loss(symmetric(net,x[ids]),y[ids])
        optimizer.zero_grad()
        f.backward()
        optimizer.step()
        loss[i] = f.detach().item()
    assert np.isfinite(loss).all()
    state = {k:v.numpy() for k,v in net.state_dict().items()}
    state.update(trace,loss=loss)
    return net.requires_grad_(False).eval(),state,origin,digest


@torch.no_grad()
def step(net,buf,index,tie):
    # First five policies. The first is adaptive, the last receives its shuffled lengths.
    assert len(tie)==32
    x,rec = inputs(buf[0,index],np.tile(tie,9))
    best = symmetric(net,torch.from_numpy(x)).argmax(1).numpy()
    shifted = np.roll(best.reshape(9,32),8,axis=1).ravel()
    picks = np.stack((best,np.zeros_like(best),np.ones_like(best),np.full_like(best,2),shifted))
    # Each control uses its own selected observations.
    history = buf[:,index]
    back = history[:,:,::-1].cumsum(axis=2)
    totals = np.take_along_axis(back,(WIDTHS[picks]-1)[...,None],axis=-1)[...,0]
    addr = np.where(totals==0,np.tile(tie,9),totals<0).astype(np.int8)
    assert np.array_equal(addr[0],rec[np.arange(len(best)),best])
    return addr,WIDTHS[best],rec.min(1)!=rec.max(1)


def evaluate(d,net,full):
    n = len(d['buy'])
    assert n==64
    role = nine.roles(d)
    buf = np.zeros((5,9*n,32),np.int8)
    actions = np.full((3,3,6,n,T),-1,dtype='int8')
    width = np.zeros((3,3,n,T),np.int8)
    disagree = np.zeros_like(width,bool)
    for t in range(T):
        j = np.flatnonzero(d['buy'][:,t])
        index = (j+n*np.arange(9)[:,None]).ravel()
        addr,w,diverse = step(net,buf,index,d['coin'][j,t])
        a = addr.reshape(5,3,3,-1)
        actions[:,:,:5,:,t][:,:,:,j] = a.transpose(1,2,0,3)
        width[:,:,:,t][:,:,j] = w.reshape(3,3,-1)
        disagree[:,:,:,t][:,:,j] = diverse.reshape(3,3,-1)
        obs = np.where(a==role[:,j,t],d['A'][:,None,j,t],d['B'][:,None,j,t])
        z = evidence(a,d['confidence'][j,t]<.75,obs==d['phase'][j,t])
        buf[:,index,:-1] = buf[:,index,1:]
        buf[:,index,-1] = z.reshape(5,-1)
    actions[:,:,5] = nine.roll(d,'full',full)
    assert np.all((actions>=0)==d['buy']) and (actions<2).all()
    assert np.all((width>0)==d['buy']) and not disagree[...,~d['buy']].any()
    for m in (1,2):
        cut = d['times'][:,2-m,None]
        mask = np.arange(T)<cut
        # The donor group can already have switched for the shift control.
        for value in (width,disagree):
            np.testing.assert_array_equal(value[:,m][:,mask],value[:,0][:,mask])
        for p in (0,1,2,3,5):
            np.testing.assert_array_equal(actions[:,m,p][:,mask],actions[:,0,p][:,mask])
        np.testing.assert_array_equal(actions[:,m,4,:,:cut.min()],actions[:,0,4,:,:cut.min()])
    d.update(action=actions,width=width,disagree=disagree)


def windows(d,m):
    delta = np.arange(T)-d['times'][:,:,None]
    masks = {}
    for j in ([],[1],[0,1,2])[m]:
        for name,lo in [('before',-12),('early',0),('late',16)]:
            masks[name+str(j+1)] = (delta[:,j]>=lo)&(delta[:,j]<lo+12)
    masks['aligned'] = ((delta>=0)&(delta<12)).any(1)
    return masks


def summarize(seed,d):
    roles = nine.roles(d)
    paid = d['buy']
    rows,lines = [],[]
    for w,world in enumerate(WORLDS):
        def hit(tip):
            return eight.answers(d,tip)==d['phase']
        exact = .5*(hit(d['A'][w]).mean()+hit(d['B'][w]).mean())-.15*paid.mean()
        for m,mode in enumerate(MODES):
            pick = d['action'][w,m]==roles[m]
            correct = hit(np.where(pick,d['A'][w],d['B'][w]))
            reward = correct.mean((1,2))-.15*paid.mean()
            for p,tag in enumerate(POLICIES):
                rows.append(dict(seed=seed,world=world,mode=mode,policy=tag,reward=reward[p],
                                 rate_A=pick[p,paid].mean(),paid_final=correct[p,paid].mean()))
            width,disagree = d['width'][w,m],d['disagree'][w,m]
            groups = np.bincount(width[disagree],minlength=33)[WIDTHS]
            frac = groups/max(1,groups.sum())
            line = dict(seed=seed,world=world,mode=mode,reward=reward[0],
                        rate_A=pick[0,paid].mean(),gain=reward[0]-exact,
                        expected_coin=exact,width=width[paid].mean(),
                        disagreement=disagree.sum()/paid.sum())
            for p,tag in enumerate(POLICIES[1:],1):
                line['vs_'+tag] = reward[0]-reward[p]
            for k,share in zip(WIDTHS,frac):
                line[f'share{k}'] = (width[paid]==k).mean()
                line[f'diff{k}'] = share
            for key,mask in windows(d,m).items():
                line['A_'+key] = pick[0,mask&paid].mean()
                line['width_'+key] = width[mask&paid].mean()
            line['passed'] = bool((frac>=.10).sum()>=2 and line['vs_shift']>0)
            lines.append(line)
    return rows,lines


def combine(lines):
    cells,changes = {},{}
    for w in WORLDS:
        cells[w] = {}
        paired = {}
        for m in MODES:
            group = [r for r in lines if (r['world'],r['mode'])==(w,m)]
            assert tuple(r['seed'] for r in group)==SEEDS
            paired[m] = np.array([r['width_aligned'] for r in group])
            stats = {k:old.estimate([row[k] for row in group]) for k in group[0]
                     if k not in ('seed','world','mode','passed')}
            result = dict(estimates=stats,passing=sum(r['passed'] for r in group))
            if w=='null':
                result['warning'] = bool(abs(stats['gain']['mean'])>.003 or abs(stats['rate_A']['mean']-.5)>.05)
            cells[w][m] = result
        changes[w] = old.estimate(paired['stable']-paired['triple'])
    clean = not any(cells['null'][m]['warning'] for m in MODES)
    checks = {}
    for w in WORLDS[:2]:
        tri = cells[w]['triple']
        check = dict(null_ok=clean,passing=tri['passing']>=10)
        check.update({k:tri['estimates'][k]['low']>0
                      for k in ('gain','vs_shift','vs_w4','vs_w12','vs_w32')})
        check['stable_guard'] = cells[w]['stable']['estimates']['vs_w32']['low']>-.002
        check['shortening'] = changes[w]['low']>0
        checks[w] = {k: bool(v) for k, v in check.items()}
    return dict(cells=cells,shortening=changes,null_ok=clean,checks=checks,
                primary=all(checks['strong'].values()),transfer=all(checks['weak'].values()))


def archive(path,arrays,check):
    if check:
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files)==set(arrays)
            for k in z.files:
                np.testing.assert_array_equal(z[k],arrays[k],strict=True)
    else:
        with path.open('xb') as f:
            np.savez_compressed(f,**arrays)


def run(folder, check=False, smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not check:
        folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,lines,inputs = [],[],[]
    keys = [909919] if smoke else SEEDS
    for i,seed in enumerate(keys):
        gate_id,net_id = prior.SEEDS[i],eight.SEEDS[i]
        gate_path = old.PREV/'results'/f'weights_{gate_id}.npz'
        net_path = nine.EIGHT/'results'/f'weights_{net_id}.npz'
        for path in (gate_path,net_path):
            manifest = path.parents[1]/'SHA256SUMS'
            assert f'{eight.sha(path)}  results/{path.name}' in manifest.read_text().splitlines()
        with np.load(gate_path,allow_pickle=False) as z:
            gate = prior.restore(z,'agent')
        with np.load(net_path,allow_pickle=False) as z:
            full = nine.restore(z,'full')
        net,state,origin,digest = train(seed,gate,smoke)
        archive(folder/f'weights_{seed}.npz',state,check)
        d = nine.worlds(seed,gate)
        evaluate(d,net,full)
        archive(folder/f'events_{seed}.npz',d,check)
        inputs.append(dict(seed=seed,gate_seed=gate_id,gate_sha256=eight.sha(gate_path),
                           net_seed=net_id,net_sha256=eight.sha(net_path),events=old.digest(d),
                           training_seed=seed+100000,training_stream=origin,training_examples=digest))
        detail,score = summarize(seed,d)
        lines.extend(score)
        rows.extend(detail)
        print(seed,'verified' if check else 'complete',flush=True)
    nine.write_table(folder/'inputs.csv',inputs,check)
    nine.write_table(folder/'lines.csv',lines,check)
    nine.write_table(folder/'metrics.csv',rows,check)
    summary = combine(lines) if not smoke else dict(smoke=True)
    versions = dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                    threads=torch.get_num_threads(),machine=platform.machine(),seeds=keys,
                    time4_sha256=eight.sha(old.PREV/'time4.py'),time6_sha256=eight.sha(eight.SIX/'time6.py'),
                    time7_sha256=eight.sha(eight.SEVEN/'time7.py'),time8_sha256=eight.sha(nine.EIGHT/'time8.py'),
                    time9_sha256=eight.sha(NINE/'time9.py'))
    for file,value in [('versions',versions),('summary',summary)]:
        path = folder/(file+'.json')
        text = json.dumps(value,indent=2,allow_nan=False)+'\n'
        if check:
            assert path.read_text()==text
        else:
            with path.open('x') as out:
                out.write(text)
    print({k:v for k,v in summary.items() if k not in ('cells','shortening')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    run(args.out,args.check,args.smoke)
