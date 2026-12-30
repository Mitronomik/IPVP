"""D-temporal-11. Frozen selector, matched single switch and alternate no-switch lengths."""
import argparse
import json
from pathlib import Path
import platform
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TEN = ROOT/'D-temporal-10-20261229'
if not TEN.exists():
    TEN = ROOT/'time10'
sys.path.insert(0,str(TEN))
import time10 as ten

nine,eight,old,prior = ten.nine,ten.eight,ten.old,ten.prior
WORLDS = ten.WORLDS
MODES = ('stable','single')
POLICIES = ('net','w4','w12','w32','paired','one')
SEEDS = tuple(range(911101,911114))
OFFSETS = (0,20000)
T = ten.T
WINDOWS = dict(before=(-12,0),early=(0,12),delay=(16,28),middle=(32,44),
               later=(48,60),late=(64,76),post=(0,76))


def inputs(i):
    gate_id,net_id = prior.SEEDS[i],ten.SEEDS[i]
    files = [old.PREV/'results'/f'weights_{gate_id}.npz',TEN/'results'/f'weights_{net_id}.npz']
    for path in files:
        assert f'{eight.sha(path)}  results/{path.name}' in (path.parents[1]/'SHA256SUMS').read_text().splitlines()
    with np.load(files[0],allow_pickle=False) as z:
        gate = prior.restore(z,'agent')
    net = ten.network()
    with np.load(files[1],allow_pickle=False) as z:
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in net.state_dict()})
    return gate,net.eval().requires_grad_(False),dict(gate_seed=gate_id,net_seed=net_id,
                   gate_sha256=eight.sha(files[0]),net_sha256=eight.sha(files[1]))


@torch.no_grad()
def select(net,history,tie):
    """World-mode-trajectory order within each of five independent policies."""
    size = len(tie)
    x,rec = ten.inputs(history[0],np.tile(tie,6))
    idx = ten.symmetric(net,torch.from_numpy(x)).argmax(1).numpy()
    width = ten.WIDTHS[idx].reshape(3,2,size)
    donor = np.repeat(width[:,:1],2,axis=1).ravel()
    lengths = np.stack((width.ravel(),*[np.full_like(idx,k) for k in ten.WIDTHS],donor))
    back = history[:,:,::-1].cumsum(axis=2)
    totals = np.take_along_axis(back,(lengths-1)[...,None],axis=-1)[...,0]
    addr = np.where(totals==0,np.tile(tie,6),totals<0).astype('int8')
    # One-step intervention is evaluated on net's own past without updating it.
    one = np.take_along_axis(back[0],(donor-1)[:,None],axis=1)[:,0]
    one = np.where(one==0,np.tile(tie,6),one<0).astype('int8')
    assert np.array_equal(addr[0],rec[np.arange(len(idx)),idx])
    return np.vstack((addr,one)).reshape(6,3,2,size),width


def evaluate(d,net):
    n = len(d['buy'])
    roles = nine.roles(d)[:2]
    buf = np.zeros((5,6*n,32),np.int8)
    actions = np.full((3,2,6,n,T),-1,dtype='int8')
    widths = np.zeros((3,2,n,T),np.int8)
    for t in range(T):
        j = np.flatnonzero(d['buy'][:,t])
        index = (j+n*np.arange(6)[:,None]).ravel()
        a,w = select(net,buf[:,index],d['coin'][j,t])
        actions[:,:,:,:,t][:,:,:,j] = a.transpose(1,2,0,3)
        widths[:,:,:,t][:,:,j] = w
        obs = np.where(a[:5]==roles[:,j,t],d['A'][:,None,j,t],d['B'][:,None,j,t])
        z = ten.evidence(a[:5],d['confidence'][j,t]<.75,obs==d['phase'][j,t])
        buf[:,index,:-1] = buf[:,index,1:]
        buf[:,index,-1] = z.reshape(5,-1)
    assert np.all((actions>=0)==d['buy']) and (actions<2).all()
    assert np.all((widths>0)==d['buy'])
    mask = np.arange(T)<=d['S'][:,None]
    for v in (actions,widths):
        np.testing.assert_array_equal(v[:,0][...,mask],v[:,1][...,mask])
    for j in (4,5):
        np.testing.assert_array_equal(actions[:,0,0],actions[:,0,j])
    d.update(action=actions,width=widths)


def windows(d):
    delta = np.arange(T)-d['S'][:,None]
    out = {k:(delta>=a)&(delta<b) for k,(a,b) in WINDOWS.items()}
    for key,(a,b) in WINDOWS.items():
        assert out[key].sum()==len(delta)*(b-a)
        assert (out[key]&d['buy']).sum()*2==out[key].sum()
    return dict(out,all=np.ones_like(delta,bool))


def summarize(d):
    roles = nine.roles(d)[:2]
    masks,paid = windows(d),d['buy']
    price = .15*paid.mean()
    records = {}
    for w,world in enumerate(WORLDS):
        def hit(tip):
            return eight.answers(d,tip)==d['phase']
        exact = .5*(hit(d['A'][w]).mean()+hit(d['B'][w]).mean())-price
        pick = d['action'][w]==roles[:,None]
        tip = np.where(pick,d['A'][w],d['B'][w])
        correct = hit(tip)
        record = dict(expected_coin=exact)
        for m,mode in enumerate(MODES):
            reward = correct[m,0].mean()-price
            record['gain_'+mode] = reward-exact
            record['A_'+mode] = pick[m,0,paid].mean()
        for key,mask in masks.items():
            charged = mask&paid
            length = d['width'][w][:,charged].mean(1)
            record['D_'+key] = length[0]-length[1]
            record['width_stable_'+key] = length[0]
            record['width_single_'+key] = length[1]
            record['A_single_'+key] = pick[1,0,charged].mean()
            record['A_stable_'+key] = pick[0,0,charged].mean()
            accuracy = correct[1][:,mask].mean(1)
            for i,tag in enumerate(POLICIES):
                record['vs_'+tag+'_'+key] = accuracy[0]-accuracy[i]
            record['accuracy_single_'+key] = accuracy[0]
            record['accuracy_stable_'+key] = correct[0,0,mask].mean()
        record['rise'] = record['D_delay']-record['D_early']
        record['fall'] = record['D_delay']-record['D_late']
        records[world] = record
    return records


def aggregate(blocks):
    assert len(blocks)==2
    return {w:{k:float((a+blocks[1][w][k])/2) for k,a in blocks[0][w].items()} for w in WORLDS}


def estimate(x):
    sem = float(np.std(x,ddof=1)/np.sqrt(len(x)))
    mean = float(np.mean(x))
    return dict(mean=mean,low=mean-2.178813*sem,high=mean+2.178813*sem,
                low90=mean-1.782288*sem,high90=mean+1.782288*sem)


def equivalent(s):
    return s['low90']>-1 and s['high90']<1


def combine(lines):
    worlds = {}
    for world in WORLDS:
        group = [r for r in lines if r['world']==world]
        stats = {k:estimate([row[k] for row in group]) for k in group[0]
                 if k not in ('seed','world')}
        passing = sum(r['D_delay']>0 for r in group)
        worlds[world] = dict(estimates=stats,passing=int(passing))
    null = worlds['null']['estimates']
    clean = equivalent(null['D_delay']) and all(abs(null['gain_'+m]['mean'])<=.003 and
            abs(null['A_'+m]['mean']-.5)<=.05 for m in MODES)
    for w in WORLDS[:2]:
        stats = worlds[w]['estimates']
        pos = lambda k:stats[k]['low']>0
        delay = pos('D_delay') and pos('rise') and worlds[w]['passing']>=10
        recovery = pos('fall') and equivalent(stats['D_late'])
        primary = clean and delay and recovery
        quality = all(pos(k) for k in ('vs_paired_delay','vs_one_delay','vs_paired_post'))
        practical = clean and all(pos('vs_'+k+'_all') for k in ('w4','w12','w32'))
        worlds[w]['checks'] = dict(delay=delay,recovery=recovery,primary=primary,
                  quality=quality,benefit=primary and quality,practical=practical)
    s = worlds['strong']['checks']
    return dict(worlds=worlds,null_ok=clean,primary=s['primary'],
                transfer=worlds['weak']['checks']['primary'],benefit=s['benefit'],practical=s['practical'])


def run(folder,check=False,smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not check:
        folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,lines,source = [],[],[]
    keys = [919901,919902] if smoke else SEEDS
    for i,seed in enumerate(keys):
        gate,net,entry = inputs(i)
        blocks = []
        for offset in OFFSETS:
            block = seed+offset
            d = nine.worlds(block,gate)
            evaluate(d,net)
            ten.archive(folder/f'events_{block}.npz',d,check)
            source.append(dict(seed=seed,block=block,events=old.digest(d),**entry))
            by_world = summarize(d)
            blocks.append(by_world)
            for w in WORLDS:
                rows.append(dict(seed=seed,block=block,world=w,**by_world[w]))
        for w,rec in aggregate(blocks).items():
            lines.append(dict(seed=seed,world=w,**rec))
        print(seed,'verified' if check else 'complete',flush=True)
    for name,data in [('inputs',source),('lines',lines),('blocks',rows)]:
        nine.write_table(folder/(name+'.csv'),data,check)
    summary = combine(lines)
    versions = dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                    threads=torch.get_num_threads(),machine=platform.machine(),seeds=keys,
                    smoke=smoke,time10_sha256=eight.sha(TEN/'time10.py'),time9_sha256=eight.sha(ten.NINE/'time9.py'))
    for file,value in [('versions',versions),('summary',summary)]:
        path = folder/(file+'.json')
        text = json.dumps(value,indent=2,allow_nan=False)+'\n'
        if check:
            assert path.read_text()==text
        else:
            with path.open('x') as out:
                out.write(text)
    print({k:v for k,v in summary.items() if k!='worlds'})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    run(args.out,args.check,args.smoke)
