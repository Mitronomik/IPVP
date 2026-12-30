"""Small controlled temporal-memory and active phase-choice experiment. CPU only."""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import time

import torch
from torch import nn
import numpy as np

SEEDS = (290321, 290339, 290363)
NETWORKS = ('mlp', 'gru', 'ssm', 'select')
CONTROLS = ('zero', 'cycle', 'random', 'react', 'bayes')
POLICIES = NETWORKS + CONTROLS + tuple('sham_' + m for m in NETWORKS)
WORLDS = ('stable', 'shift', 'gone', 'jitter', 'period3', 'period5')
H, W, T = 6, 4, 12
N_TRAIN, N_TEST, STEPS, BATCH = 32768, 512, 720, 256


def rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def events(seed, n, train):
    """Draw all potential observations independently of any decisions."""
    r = rng(seed, 100 if train else 200)
    old = r.integers(W, size=n)
    new = (old + r.integers(1, W, size=n)) % W
    rows = np.arange(W)
    if train:
        active = np.broadcast_to(old[:, None, None] == rows, (n, T, W)).copy()
        post = np.where(r.random(n) < .5, old, new)
        active[:, 5:] = post[:, None, None] == rows
    else:
        active = np.broadcast_to(old[:, None, None] == rows, (len(WORLDS), n, T, W)).copy()
        active[1, :, 5:] = new[:, None, None] == rows
        active[2, :, 5:] = False
        active[3, :, 5:] = r.integers(W, size=(n, T-5, 1)) == rows
        blocks = np.arange((T-5)*W).reshape(T-5, W)
        for period in (3, 5):
            active[WORLDS.index(f'period{period}'), :, 5:] = (
                blocks % period == r.integers(period, size=(n, 1, 1)))
    u = r.random((n, T, W))
    signals = u < np.where(active, .8, .03)
    return active, signals, u


def common_schedule(seed, n, train):
    return rng(seed, 101 if train else 201).integers(W, size=(n, T))


def at(array, positions):
    return np.take_along_axis(array, positions[..., None], axis=-1)[..., 0]


def record(pos, bit, prev):
    delta = (W + pos - prev) / 7 if prev is not None else np.zeros(len(pos))
    a = np.eye(W, dtype=np.float32)[pos]
    return np.column_stack((a, bit, delta)).astype(np.float32)


def history(pos, obs, length=H):
    """Decision t sees observations through t-1; zero-pad at the left."""
    n = len(pos)
    a = np.zeros((n, length + T, W + 2), dtype=np.float32)
    for t in range(T):
        a[:, t+length] = record(pos[:, t], obs[:, t], None if t == 0 else pos[:, t-1])
    return np.lib.stride_tricks.sliding_window_view(a, length, axis=1)[:, :T].swapaxes(-1,-2)


class Diagonal(nn.Module):
    """Adaptive vs constant diagonal rates, zero-order input hold on each step."""
    def __init__(self, selective):
        super().__init__()
        self.write = nn.Linear(6, 32)
        self.selective = selective
        if selective:
            self.rate = nn.Linear(6, 32)
        else:
            self.rate = nn.Parameter(torch.zeros(32))
        size = 10 if selective else 14
        self.out = nn.Sequential(nn.Linear(32, size), nn.Tanh(), nn.Linear(size, W))

    def forward(self, x):
        # A first ever observation has no prior timestamp. Use one nominal 4-block
        # integration step. All left padding is strictly inert.
        valid = x[:, :, :W].sum(-1, keepdim=True)
        elapsed = x[:, :, -1:] * (7 / 4)
        elapsed = torch.where(elapsed == 0, 1.0, elapsed) * valid
        rate = self.rate(x) if self.selective else self.rate
        keep = torch.exp(-nn.functional.softplus(rate) * elapsed)
        updates = (1-keep) * torch.tanh(self.write(x))
        h = torch.zeros_like(updates[:, 0])
        for t in range(x.shape[1]):
            h = h * keep[:, t] + updates[:, t]
        return self.out(h)


class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(6, 13)
        self.out = nn.Linear(13, W)

    def forward(self, x):
        h = x.new_zeros((len(x), 13))
        for row in x.unbind(dim=1):
            h = torch.where(row[:, :W].sum(-1, keepdim=True)>0, self.cell(row, h), h)
        return self.out(h)


def network(name):
    if name == 'mlp':
        return nn.Sequential(nn.Flatten(), nn.Linear(H*6, 20), nn.Tanh(), nn.Linear(20, W))
    if name == 'gru':
        return Recurrent()
    if name in ('ssm', 'select'):
        return Diagonal(name == 'select')
    raise ValueError(name)


def training_data(seed, n, steps):
    active, signals, _ = events(seed, n, True)
    a = common_schedule(seed, n, True)
    b = at(signals, a)
    x = history(a, b)
    indices = rng(seed, 102).integers(n*T, size=(steps, BATCH))
    return x, a, b, indices


def train_models(seed, n, steps):
    x, a, b, idx = training_data(seed, n, steps)
    weights = {}
    models = {}
    # 2 low bits select phase, third bit stores observed feedback.
    raw = {'observed': (a + W*b).astype(np.uint8),
           'loss': np.zeros((len(NETWORKS),steps), np.float32)}
    for j,name in enumerate(NETWORKS):
        torch.manual_seed(seed*10+j)
        model = network(name)
        optimizer = torch.optim.Adam(model.parameters(), lr=.004)
        for i,k in enumerate(idx):
            rows, ts = np.divmod(k, T)
            out = model(torch.from_numpy(x[rows, ts]))
            chosen = torch.from_numpy(a[rows, ts])
            signal = torch.from_numpy(b[rows, ts].astype(np.float32))
            logits = out.gather(1, chosen[:,None]).squeeze(1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, signal)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            raw['loss'][j,i] = loss.detach().item()
        models[name] = model.eval()
        for key,v in model.state_dict().items():
            weights[f'{name}/{key}'] = v.numpy().copy()
    return models, raw, weights


def restore(weights):
    out = {}
    for name in NETWORKS:
        model = network(name)
        model.load_state_dict({k:torch.from_numpy(weights[name+'/'+k]) for k in model.state_dict()})
        out[name] = model.eval()
    return out


@torch.no_grad()
def passive(model, x, target):
    """Return conditional squared error on each history and cycle, phase averaged."""
    z = torch.from_numpy(np.ascontiguousarray(x.reshape(-1, x.shape[-2], x.shape[-1])))
    forecasts = torch.cat([model(piece).sigmoid() for piece in z.split(2048)]).numpy()
    errors = ((forecasts.reshape(target.shape) - target)**2).mean(-1)
    return errors


@torch.no_grad()
def choose(policy, models, signals, schedule):
    """No latent event mask is accessible; the single selected bit drives decisions."""
    n = len(signals)
    pos = np.zeros((n,T), int)
    feedback = np.zeros((n,T), bool)
    belief = np.full((n,W), 1/W)
    rows = np.arange(n)
    window = np.zeros((n,H,6),dtype=np.float32)
    for t in range(T):
        if policy == 'zero':
            act = np.zeros(n,int)
        elif policy == 'cycle':
            act = np.full(n,t%W)
        elif policy == 'random':
            act = schedule[:,t]
        elif policy == 'react':
            act = np.zeros(n,int) if not t else (pos[:,t-1]+~feedback[:,t-1]) % W
        elif policy == 'bayes':
            if t==5:
                belief = .5*belief + (.5/(W-1))*(1-belief)
            act = belief.argmax(1)
        else:
            model = models[policy.removeprefix('sham_')]
            act = model(torch.from_numpy(window)).argmax(dim=1).numpy()
        pos[:,t] = act
        source = schedule[:,t] if policy.startswith('sham_') else act
        feedback[:,t] = signals[rows,t,source]
        if policy == 'bayes':
            prob = np.where(act[:,None]==np.arange(W), .8, .03)
            belief *= np.where(feedback[:,t,None],prob,1-prob)
            belief /= belief.sum(1,keepdims=True)
        window[:,:-1] = window[:,1:].copy()
        window[:,-1] = record(act, feedback[:,t], None if not t else pos[:,t-1])
    return pos, feedback


def evaluate(seed, models, n):
    active, signals, u = events(seed,n,False)
    schedule = common_schedule(seed,n,False)
    # Negative fixed-schedule pair, same noise, stable phase 2 vs no event.
    zero = np.zeros_like(schedule)
    pulse = u < np.where(np.arange(W)==2,.8,.03)
    absent = u < .03
    z1 = at(pulse,zero)
    z2 = at(absent,zero)
    np.testing.assert_array_equal(z1,z2)
    if not np.any(pulse!=absent):
        raise AssertionError('No off-phase differences in the negative control.')
    names = (len(POLICIES),len(WORLDS),n,T)
    trace = np.zeros(names,np.uint8)
    errors = np.full((len(NETWORKS),3,len(WORLDS),n), np.nan, np.float64)
    flat_signals = signals.reshape(-1,T,W)
    repeated = np.tile(schedule, (len(WORLDS),1))
    seen = at(flat_signals,repeated)
    target = np.where(active.reshape(-1,T,W),.8,.03)
    for variant, length in enumerate((H, H, 11)):
        x = history(repeated,seen,length)
        if variant==1:
            x=x.copy()
            x[x[:,:,:,-1]>0,-1] = W/7
        for i,name in enumerate(NETWORKS):
            if length!=H and name=='mlp':
                continue
            e = passive(models[name],x,target)
            errors[i,variant] = e[:,5:].mean(1).reshape(len(WORLDS),n)
    for j,name in enumerate(POLICIES):
        pos, feedback = choose(name, models, flat_signals, repeated)
        trace[j] = (pos+W*feedback).reshape(len(WORLDS),n,T)
    # In a common prefix paired decisions and signals must be identical.
    if not np.all(trace[:,:,:,:5] == trace[:,:1,:,:5]):
        raise AssertionError('Paired continuations diverged before shift.')
    return {'event':np.packbits(active,axis=-1), 'signal':np.packbits(signals,axis=-1),
            'zero_control':np.packbits(z1,axis=-1), 'trace':trace,'brier':errors}


def hits(raw):
    a = raw['trace'] % W
    active = np.unpackbits(raw['event'],axis=-1,count=W)
    return np.stack([at(active,p) for p in a])


def summary(seed, raw):
    hit = hits(raw)
    rows, results = [], []
    for j,name in enumerate(POLICIES):
        act = raw['trace'][j] % W
        dt = np.diff(act.astype(int),axis=-1) + W
        for k,world in enumerate(WORLDS):
            v = hit[j,k]
            row = dict(seed=seed, policy=name, world=world,
                       late=v[:,8:].mean(), post=v[:,5:].mean(),
                       early=v[:,5:8].any(1).mean(),
                       delay_capped=np.where(v[:,5:].any(1),v[:,5:].argmax(1),7).mean(),
                       missed=(~v[:,5:].astype(bool).any(1)).mean(),
                       switch=(dt[k,:,4:]!=4).mean())
            for i,b in enumerate(('brier','brier_constant_dt','brier_11')):
                row[b] = float(raw['brier'][j,i,k].mean()) if (j<4 and not (i==2 and j==0)) else ''
            rows.append(row)
        if name in NETWORKS:
            stable, shift = hit[j,0,:,8:].mean(), hit[j,1,:,8:].mean()
            gain = shift-hit[POLICIES.index('sham_'+name),1,:,8:].mean()
            early = hit[j,1,:,5:8].any(1).mean()
            vs_react = hit[j,1,:,5:].mean()-hit[POLICIES.index('react'),1,:,5:].mean()
            jitter = hit[j,3,:,5:].mean()
            results.append(dict(seed=seed,network=name,stable=stable,shift=shift,
                                vs_sham=gain,jitter=jitter,early=early,vs_react=vs_react,
                                rhythm=bool(stable>=.7 and shift>=.6 and gain>=.2 and .21<=jitter<=.29),
                                fast=bool(early>=.65 and vs_react>0)))
    boot = rng(seed,202).integers(hit.shape[2], size=(5000,hit.shape[2]))
    contrasts = []
    for j,other in enumerate(NETWORKS[:-1]):
        old = raw['brier'][j,0,1]
        db = old-raw['brier'][3,0,1]
        dh = hit[3,1,:,5:].mean(1)-hit[j,1,:,5:].mean(1)
        blo,bhi = np.quantile(db[boot].mean(1),[.025,.975])
        hlo,hhi = np.quantile(dh[boot].mean(1),[.025,.975])
        frac = db.mean()/old.mean()
        contrasts.append(dict(seed=seed,control=other,brier_drop=db.mean(),brier_relative=frac,
                              drop_low=blo,drop_high=bhi,post_gain=dh.mean(),gain_low=hlo,gain_high=hhi,
                              preferred=bool(frac>=.05 and dh.mean()>=.03 and blo>0 and hlo>0)))
    return rows,results,contrasts


def save_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(out, smoke=False, check=False):
    setup()
    ss,n,m,steps = ((77701,),512,32,12) if smoke else (SEEDS,N_TRAIN,N_TEST,STEPS)
    def check_archive(path, data):
        with np.load(path,allow_pickle=False) as src:
            if set(data)!=set(src.files):
                raise ValueError(path)
            for k,v in data.items():
                np.testing.assert_array_equal(v,src[k],strict=True)
    if not check:
        out.mkdir(parents=True,exist_ok=False)
    rows,decisions,comparisons = [],[],[]
    for seed in ss:
        start=time.monotonic()
        models, train, weights = train_models(seed,n,steps)
        raw=evaluate(seed,restore(weights),m)
        for label,data in [('fit',train),('weights',weights),('test',raw)]:
            p=out/f'{label}_{seed}.npz'
            if check:
                check_archive(p,data)
            else:
                np.savez_compressed(p,**data)
        metrics,decision,contrasts=summary(seed,raw)
        rows.extend(metrics)
        decisions.extend(decision)
        comparisons.extend(contrasts)
        print('seed',seed,'completed',round(time.monotonic()-start,1),'sec',flush=True)
    meta=dict(seeds=ss,worlds=WORLDS,networks=NETWORKS,policies=POLICIES,
              parameters={k:sum(v.numel() for v in m.parameters()) for k,m in models.items()},
              python=sys.version.split()[0],platform=platform.machine(),
              numpy=np.__version__,torch=str(torch.__version__),threads=torch.get_num_threads(),
              rhythm={k:all(x['rhythm'] for x in decisions if x['network']==k) for k in NETWORKS},
              fast={k:all(x['fast'] for x in decisions if x['network']==k) for k in NETWORKS},
              selective=all(x['preferred'] for x in comparisons))
    tables={'metrics.csv':rows,'decisions.csv':decisions,'comparisons.csv':comparisons}
    if not check:
        for name,data in tables.items():
            save_csv(out/name,data)
        (out/'run.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    else:
        for name,data in tables.items():
            with (out/name).open() as f:
                saved=list(csv.DictReader(f))
            if [{k:str(v) for k,v in r.items()} for r in data]!=saved:
                raise ValueError(name)
        if json.loads((out/'run.json').read_text())!=json.loads(json.dumps(meta)):
            raise ValueError('run.json')
        print('Exact replay passed.')
    print(json.dumps(meta,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    run(args.out,args.smoke,args.check)
