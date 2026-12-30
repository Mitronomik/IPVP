"""D-temporal-09: held-out transfer with frozen weights and paired switch schedules."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EIGHT = ROOT/'D-temporal-08-20261229'
if not EIGHT.exists():
    EIGHT = ROOT/'time8'
sys.path.insert(0,str(EIGHT))
import time8 as prev
prior, old, T = prev.prior, prev.old, prev.T

SEEDS = tuple(range(890901,890914))
WORLDS = ('strong','weak','null')
MODES = ('stable','single','triple')
NETS = ('full','blind')
POLICIES = NETS+('balanced','coin','A','B')
LIMITS = dict(gain=.005,vs_blind=.005,before=.6,late=.6,recovery=.15)
NULL = dict(gain=0.,vs_blind=0.,before=.5,late=.5,recovery=0.)


def worlds(seed, gate, n=64):
    d = prev.worlds(seed,gate,300,n)
    for k in ('I','C','switch'):
        del d[k]
    use_strong = np.repeat(prior.rng(seed,305).random((n//16,T)) < .5,16,axis=0)
    d['strong_mask'] = use_strong
    for k in ('A','B'):
        a,b = d[k]
        d[k] = np.stack((a,np.where(use_strong,a,b),b))
    random = prior.rng(seed,306)
    def draw(lo):
        return np.repeat(random.integers(lo,lo+9,n//16),16)
    d['times'] = np.column_stack((draw(44),d['S'],draw(140))).astype(np.int16)
    assert np.all(np.diff(d['times'],axis=1)>=28)
    return d


def roles(d):
    flips = np.arange(T)>=d['times'][:,:,None]
    count = np.stack((np.zeros_like(flips[:,1]),flips[:,1],flips.sum(1)))
    return (d['start'][:,None]^(count%2)).astype(np.int8)


def restore(archive, tag):
    net = prev.network()
    net.load_state_dict({k:torch.from_numpy(archive[tag+'_'+k]) for k in net.state_dict()})
    return net.requires_grad_(False).eval()


def balance(history,i,tie):
    # The stage-08 rule, evaluated from the last 12 purchases of each trajectory.
    past = history[i].sum(axis=1)
    return np.where(past==0,tie,past<0).astype(np.int8)


def roll(d, policy, net=None):
    n = len(d['buy'])
    w,m = len(WORLDS),len(MODES)
    role = roles(d)
    out = np.full((w,m,n,T),-1,np.int8)
    memory = prev.Memory(w*m*n,policy=='blind')
    history = np.zeros((w*m*n,12),np.int8)
    for t in range(T):
        paid = np.flatnonzero(d['buy'][:,t])
        i = (paid[None,:]+n*np.arange(w*m)[:,None]).ravel()
        tie = np.tile(d['coin'][paid,t],w*m)
        if policy in NETS:
            a = prev.select(net,memory.read(i),tie)
        elif policy=='balanced':
            a = balance(history,i,tie)
        elif policy=='coin':
            a = tie
        elif policy in ('A','B'):
            a = np.tile((role[:,paid,t]^int(policy=='B')).ravel(),w)
        else:
            raise ValueError(policy)
        a3 = a.reshape(w,m,-1)
        out[:,:,paid,t] = a3
        if policy in NETS+('balanced',):
            tip = np.where(a3==role[:,paid,t],d['A'][:,None,paid,t],d['B'][:,None,paid,t]).ravel()
            L,y,low = [np.tile(v[paid,t],w*m) for v in (d['L'],d['phase'],d['confidence']<.75)]
            if policy=='balanced':
                history[i,:-1] = history[i,1:]
                history[i,-1] = (1-2*a)*(2*low-1)*(4*(tip==y)-3)
            else:
                memory.push(i,a,tip,L,y,low)
    return out


def evaluate(d,nets):
    a = np.stack([roll(d,p,nets.get(p)) for p in POLICIES],axis=2)
    assert np.all((a>=0)==d['buy']) and np.all(a<2)
    for m,k in ((1,1),(2,0)):
        pre = np.arange(T)<d['times'][:,k,None]
        np.testing.assert_array_equal(a[:,0][:,:,pre],a[:,m][:,:,pre])
    d['action'] = a


def windows(d,mode):
    masks = {}
    if mode=='stable':
        return masks
    shifts = np.arange(T)-d['times'][:,:,None]
    if mode=='single':
        delta = shifts[:,1]
        masks.update(before=(delta>=-48)&(delta<0),early=(delta>=0)&(delta<16),
                     late=np.broadcast_to(np.arange(T)>=144,delta.shape))
    for j in ([1] if mode=='single' else [0,1,2]):
        delta = shifts[:,j]
        masks[f'early{j+1}'] = (delta>=0)&(delta<12)
        masks[f'late{j+1}'] = (delta>=16)&(delta<28)
    return masks


def summarize(seed,d):
    paid = d['buy']
    role = roles(d)
    lines,rows = [],[]
    for w,world in enumerate(WORLDS):
        for m,mode in enumerate(MODES):
            scores = {}
            masks = windows(d,mode)
            for p,tag in enumerate(POLICIES):
                pick = d['action'][w,m,p] == role[m]
                tip = np.where(pick,d['A'][w],d['B'][w])
                hit = prev.answers(d,tip)==d['phase']
                row = dict(seed=seed,world=world,mode=mode,policy=tag,paid=int(paid.sum()),
                           reward=hit.mean()-.15*paid.mean(),accuracy=hit.mean(),
                           paid_final=hit[paid].mean(),rate_A=pick[paid].mean())
                row.update({k:pick[mask&paid].mean() for k,mask in masks.items()})
                for k in list(row):
                    if k.startswith('late'):
                        row['recovery'+k[4:]] = row[k]-row['early'+k[4:]]
                scores[tag] = row
                rows.append(row)
            exact = (scores['A']['reward']+scores['B']['reward'])/2
            r = dict(scores['full'])
            r.pop('policy')
            r['gain'] = r['reward']-exact
            r['expected_coin'] = exact
            for tag in POLICIES[1:]:
                r['vs_'+tag] = r['reward']-scores[tag]['reward']
            if mode=='single':
                r['passed'] = bool(all(r[k]>=v for k,v in LIMITS.items()))
            lines.append(r)
    return rows,lines


def combine(lines):
    cells = {}
    changes = {}
    for world in WORLDS:
        cells[world] = {}
        paired = {}
        for mode in MODES:
            group = [r for r in lines if (r['world'],r['mode'])==(world,mode)]
            assert tuple(r['seed'] for r in group)==SEEDS
            paired[mode] = np.array([r['vs_balanced'] for r in group])
            s = {k:old.estimate([row[k] for row in group]) for k in group[0]
                 if k not in ('seed','world','mode','paid','passed')}
            result = dict(estimates=s)
            if world=='null':
                result['warning'] = bool(abs(s['gain']['mean'])>.003 or abs(s['rate_A']['mean']-.5)>.05)
            if mode=='single':
                passing = sum(r['passed'] for r in group)
                bounds = all(s[k]['low']>v for k,v in NULL.items())
                result.update(passing=passing,lower_bounds=bounds,passed=passing>=10 and bounds)
            if mode=='triple':
                shifts = [bool(s[f'late{j}']['low']>.50 and s[f'recovery{j}']['low']>0)
                          for j in range(1,4)]
                result.update(shifts=shifts,passed=bool(all(shifts) and s['gain']['low']>0 and
                                                       s['vs_blind']['low']>0))
            cells[world][mode] = result
        changes[world] = old.estimate(paired['stable']-paired['triple'])
    clean = not any(cells['null'][mode]['warning'] for mode in MODES)
    compare = {}
    for world in WORLDS[:2]:
        compare[world] = {}
        for mode in MODES:
            ci = cells[world][mode]['estimates']['vs_balanced']
            compare[world][mode] = ('blocked' if not clean else 'full' if ci['low']>0 else
                                    'balanced' if ci['high']<0 else 'uncertain')
    return dict(cells=cells,null_ok=clean,primary=clean and cells['weak']['single']['passed'],
                replication=clean and cells['strong']['single']['passed'],
                adaptation={w:clean and cells[w]['triple']['passed'] for w in WORLDS[:2]},
                comparison=compare,uniform=all(x=='full' for m in compare.values() for x in m.values()),
                stable_minus_triple=changes,
                declines={w:bool(clean and changes[w]['low']>0) for w in WORLDS[:2]})


def write_table(path,rows,check):
    keys = dict.fromkeys(k for row in rows for k in row)
    prior.table(path,[{k:r.get(k,'') for k in keys} for r in rows],check)


def run(folder, check=False, smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not check:
        folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,lines,inputs = [],[],[]
    keys = [899909] if smoke else SEEDS
    for i,seed in enumerate(keys):
        gate_id,net_id = prior.SEEDS[i],prev.SEEDS[i]
        gate_path = old.PREV/'results'/f'weights_{gate_id}.npz'
        net_path = EIGHT/'results'/f'weights_{net_id}.npz'
        for path in (gate_path,net_path):
            manifest = path.parents[1]/'SHA256SUMS'
            assert f'{prev.sha(path)}  results/{path.name}' in manifest.read_text().splitlines()
        with np.load(gate_path,allow_pickle=False) as z:
            gate = prior.restore(z,'agent')
        with np.load(net_path,allow_pickle=False) as z:
            nets = {k:restore(z,k) for k in NETS}
        d = worlds(seed,gate)
        evaluate(d,nets)
        path = folder/f'events_{seed}.npz'
        if check:
            with np.load(path,allow_pickle=False) as z:
                assert set(d)==set(z.files)
                for k in d:
                    np.testing.assert_array_equal(z[k],d[k],strict=True)
        else:
            with path.open('xb') as f:
                np.savez_compressed(f,**d)
        inputs.append(dict(seed=seed,gate_seed=gate_id,gate_sha256=prev.sha(gate_path),
                           net_seed=net_id,net_sha256=prev.sha(net_path),events=old.digest(d)))
        detail,score = summarize(seed,d)
        lines.extend(score)
        rows.extend(detail)
        print(seed,'verified' if check else 'complete',flush=True)
    write_table(folder/'inputs.csv',inputs,check)
    write_table(folder/'lines.csv',lines,check)
    write_table(folder/'metrics.csv',rows,check)
    summary = combine(lines) if not smoke else dict(smoke=True)
    versions = dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                    threads=torch.get_num_threads(),machine=platform.machine(),seeds=keys,
                    time4_sha256=prev.sha(old.PREV/'time4.py'),time6_sha256=prev.sha(prev.SIX/'time6.py'),
                    time7_sha256=prev.sha(prev.SEVEN/'time7.py'),time8_sha256=prev.sha(EIGHT/'time8.py'),
                    rule_sha256=prev.sha(EIGHT/'rule.py'))
    for file,value in [('versions',versions),('summary',summary)]:
        path = folder/(file+'.json')
        text = json.dumps(value,indent=2,allow_nan=False)+'\n'
        if check:
            assert path.read_text()==text
        else:
            with path.open('x') as out:
                out.write(text)
    print({k:v for k,v in summary.items() if k not in ('cells','stable_minus_triple')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    run(args.out,args.check,args.smoke)
