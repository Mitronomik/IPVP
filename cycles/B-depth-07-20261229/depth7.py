"""B-depth-07. Paired 2 x 2 comparison on unseen initial evidence counts."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

OLD = Path(__file__).resolve().parents[1] / 'B-depth-06-20261229'
if not OLD.exists():
    OLD = OLD.parent / 'depth6'
sys.path.insert(0, str(OLD))
import depth6 as d6

d4, d5 = d6.d4, d6.d5
SEEDS = tuple(range(47001, 47014))
PANELS = (('base', 11, 2048), ('new', 12, 2048), ('held', 13, 4096))
ARMS = ('masked', 'teacher', 'direct_masked', 'rule', 'force_first', 'force_second',
        'O', 'blind', 'full', 'direct', 'old_student', 'old_direct')
WIDTH = dict(masked=4, teacher=24, direct_masked=4, rule=0, O=0, full=4, direct=4,
             old_student=4, old_direct=4)
TRAIN = ('masked', 'full', 'direct_masked', 'direct')
T = d5.TARIFFS


def observations(seed, stage, n):
    if stage != 13:
        return d4.draw(seed, stage, n)[:4]
    r = d5.rng(seed, stage)
    count = r.choice([2,4,5,6], (n,4), p=[.30,.30,.25,.15]).astype('int8')
    y = r.integers(2, size=n, dtype=np.int8)
    signs = 2*r.integers(2, size=(n,3), dtype=np.int8)-1
    truth = (2*y[:,None]-1)*d5.prev.paths(signs)
    balance = (truth*(2*r.binomial(count, .8)-count)).astype('int8')
    x = np.column_stack((count, balance, signs))
    offer = r.choice([1,3], size=n).astype('int8')
    fresh = (2*y[:,None]-1)*np.where(r.random((n,3)) < .80, 1, -1).astype('int8')
    return x, y, offer, fresh


def censor(x):
    obs = x.copy()
    obs[:, :4] = 0
    return obs


def frozen(seed):
    path = OLD/'results'/f'line{seed}.npz'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert f'{digest}  results/{path.name}' in (OLD/'SHA256SUMS').read_text().splitlines()
    with np.load(path, allow_pickle=False) as z:
        return d6.restore(z, 'student_', 4), d6.restore(z, 'direct_', 4), digest


def train(core, teachers, seed, n=65536, steps=1800):
    state = {}
    systems = {arm: {} for arm in TRAIN}
    idx = np.arange(n)
    for stage, name in ((1,'second'), (2,'first')):
        x,y,offer,fresh = observations(seed, stage, n)
        p = d5.forecast(core, x, offer, fresh)
        r = d5.rng(seed, stage+20)
        a = r.integers(1,3,size=n,dtype=np.int8)
        price = r.uniform(0,.1,size=n)
        batch = d5.rng(seed, stage+30).integers(n,size=(steps,256))
        f = d5.before(x, p[:,0], offer, price)
        g = d5.after(f, p[:,0], a, p[idx,a])
        u = d5.value(p,y,price)
        cols = torch.zeros(n, dtype=torch.long) if stage == 1 else torch.LongTensor(a-1)
        inp = g if stage == 1 else f
        soft = teachers[2-stage](inp).gather(1,cols[:,None]).flatten()
        hidden = inp.clone()
        hidden[:, :4] = 0
        state[name+'_digest'] = d5.digest(x,y,offer,fresh,p,a,price,batch,soft.numpy())
        state[name+'_action'] = a
        for arm, nets in systems.items():
            features = hidden if arm.endswith('masked') else inp
            if arm.startswith('direct'):
                if stage == 1:
                    target = u[:,3]-u[idx,a]
                else:
                    # Each direct arm uses its own continuation and its own information.
                    obs = g.clone()
                    if arm == 'direct_masked':
                        obs[:, :4] = 0
                    end = np.where(nets['second'](obs).numpy().ravel() > 0, 3, a)
                    target = u[idx,end]-u[:,0]
                labels = torch.Tensor(target)
            else:
                labels = soft
            torch.manual_seed(seed*10+stage)
            net = d6.model(4,name)
            optimizer = torch.optim.Adam(net.parameters(),lr=.005)
            losses = np.empty(steps, dtype=np.float32)
            for i,b in enumerate(batch):
                out = net(features[b]).gather(1,cols[b,None]).flatten()
                loss = (out-labels[b]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses[i] = loss.detach().item()
            nets[name] = net.eval().requires_grad_(False)
            tag = arm+'_'+name+'_'
            state[tag+'loss'] = losses
            state[tag+'target_digest'] = d5.digest(labels.numpy())
            state.update({tag+k:v.numpy() for k,v in net.state_dict().items()})
    return {arm:(m['first'],m['second']) for arm,m in systems.items()}, state


def decisions(nets, params, x, offer, p):
    plans, proposals = [], []
    hidden = censor(x)
    for j,t in enumerate(T):
        actions = {}
        for arm, pair in nets.items():
            info = hidden if arm.endswith('masked') else x
            plan, prop = d5.choose(*pair, info, p, offer, t)
            actions[arm] = plan[:,0]
            if arm == 'masked':
                proposals.append(prop)
                actions.update(force_first=plan[:,1],force_second=plan[:,2],O=plan[:,4])
        actions['rule'] = d6.rule(x,offer,p,params[j])
        plans.append(actions)
    for actions in plans:
        actions['blind'] = plans[1]['masked']
    choices = np.stack([np.column_stack([v[k] for k in ARMS]) for v in plans],axis=1)
    return choices.astype('int8'), np.stack(proposals,axis=1)


def summarize(seed, panel, y, p, choices, proposal):
    # The first eight columns exactly match the control order of round 06.
    original = d6.summarize(seed,panel,y,p,choices[:,:,:8],proposal)
    row = {k:v for k,v in original.items() if not k.startswith(('mac_', 'reward_', 'charged_'))}
    row['mac_ratio'] = original['mac_ratio']
    row['charged_vs_teacher'] = original['charged_vs_teacher']
    row['vs_direct_masked'] = row.pop('vs_direct')
    preds = p[np.arange(len(y))[:,None,None],choices].astype(float)
    errors = (preds-y[:,None,None])**2
    distance = abs(preds-y[:,None,None])
    quota = d5.K[choices].astype(int)
    fees = quota*T[None,:,None]
    u = .24-errors-fees
    metrics = {}
    for arm,w in WIDTH.items():
        i = ARMS.index(arm)
        mac = w*(13+15*(choices[:,:,i] > 0).mean())
        delta = quota[:,:,i]-quota[:,:,1]
        err_gain = errors[:,:,1]-errors[:,:,i]
        fee_gap = fees[:,:,i]-fees[:,:,1]
        gap = u[:,:,i]-u[:,:,1]
        more, fewer = delta > 0, delta < 0
        metrics[arm] = dict(seed=seed, panel=panel, arm=arm, mac=mac, reward=u[:,:,i].mean(),
            charged=u[:,:,i].mean()-mac*.010/288, mse=errors[:,:,i].mean(),
            accuracy=(distance[:,:,i] < .5).mean()+.5*(distance[:,:,i] == .5).mean(),
            quota=quota[:,:,i].mean(), cost=fees[:,:,i].mean(), higher=more.mean(),
            lower=fewer.mean(), excess=delta.clip(min=0).mean(), missing=(-delta).clip(min=0).mean(),
            excess_error_gain=(more*err_gain).mean(), excess_cost=(more*fee_gap).mean(),
            more_gain=(more*gap).mean(), fewer_gain=(fewer*gap).mean(), equal_gain=((delta==0)*gap).mean())
    m,f = metrics['masked'], metrics['full']
    row.update(mask_gain=m['reward']-f['reward'], less_excess=f['excess']-m['excess'],
               mse_change=m['mse']-f['mse'], charge_gain=m['charged']-f['charged'],
               direct_mask_gain=metrics['direct_masked']['reward']-metrics['direct']['reward'],
               vs_old=m['reward']-metrics['old_student']['reward'],
               charged_vs_rule=m['charged']-metrics['rule']['charged'])
    for j,tag in enumerate(('low','mid','high')):
        row['mask_gain_'+tag] = (u[:,j,0]-u[:,j,8]).mean()
        row['less_excess_'+tag] = (np.maximum(0,quota[:,j,8]-quota[:,j,1])-
                                   np.maximum(0,quota[:,j,0]-quota[:,j,1])).mean()
    return row,list(metrics.values())


def combine(rows):
    panels = {}
    for panel,_,_ in PANELS:
        group = [r for r in rows if r['panel'] == panel]
        assert [r['seed'] for r in group] == list(SEEDS)
        stats = {k:d4.ci([r[k] for r in group]) for k in group[0]
                 if k not in ('seed','panel','n','passed')}
        count = sum(r['passed'] for r in group)
        preserved = (count >= 10 and stats['vs_teacher'][1] > -.002 and
                     all(stats[k][1] > 0 for k in ('vs_O','vs_force_first','vs_force_second',
                                                   'vs_random','vs_blind','charged_vs_teacher')))
        panels[panel] = dict(passing=count,preserved=preserved,estimates=stats)
    h = panels['held']['estimates']
    checks = dict(preserved=panels['held']['preserved'], gain=h['mask_gain'][1] > 0,
                  less_excess=h['less_excess'][1] > 0, accuracy_guard=h['mse_change'][2] < .002,
                  base_guard=panels['base']['estimates']['mask_gain'][1] > -.002)
    additional = {k:h[k][1] > 0 for k in ('direct_mask_gain','vs_direct_masked','vs_old','charged_vs_rule')}
    return dict(primary=all(checks.values()),checks=checks,additional=additional,panels=panels)


def line(seed, small=False):
    key = 41001 if small else seed-6000
    core,hc = d4.load_core(key)
    mentor,params,ht = d6.teacher(key+4000)
    old_student,old_direct,ho = frozen(key+5000)
    nets,data = train(core,mentor,seed,1024,20) if small else train(core,mentor,seed)
    nets.update(teacher=mentor,old_student=old_student,old_direct=old_direct)
    data.update(seed=np.array(seed),key=np.array(key),params=params,tariffs=T,
                core_digest=np.array(hc),teacher_digest=np.array(ht),old_digest=np.array(ho))
    rows,details = [],[]
    for panel,stage,n in PANELS:
        x,y,offer,fresh = observations(seed,stage,256 if small else n)
        p = d5.forecast(core,x,offer,fresh)
        choices,proposal = decisions(nets,params,x,offer,p)
        row,extra = summarize(seed,panel,y,p,choices,proposal)
        rows.append(row)
        details.extend(extra)
        block = dict(x=x,y=y,offer=offer,fresh=fresh,p=p,choices=choices,proposal=proposal)
        data.update({panel+'_'+k:v for k,v in block.items()})
    return rows,details,data


def save(path,text,verify):
    if verify:
        assert path.read_text()==text, path
    else:
        with path.open('x') as out:
            out.write(text)


def run(folder,verify=False,smoke=False):
    import io
    if not __debug__:
        raise RuntimeError('Assertions required')
    d5.prev.setup()
    if not verify:
        folder.mkdir(exist_ok=False)
    rows,details = [],[]
    for seed in ((947010,) if smoke else SEEDS):
        summary,extra,data = line(seed,smoke)
        rows.extend(summary)
        details.extend(extra)
        path = folder/f'line{seed}.npz'
        if verify:
            with np.load(path, allow_pickle=False) as z:
                assert set(z.files)==set(data)
                for k,v in data.items():
                    np.testing.assert_array_equal(v,z[k],strict=True)
        else:
            with path.open('xb') as f:
                np.savez_compressed(f,**data)
        print(seed,'verified' if verify else 'complete',flush=True)
    stats = combine(rows) if not smoke else dict(smoke=True)
    versions = dict(python=platform.python_version(),machine=platform.machine(),
                    torch=str(torch.__version__),numpy=np.__version__,threads=torch.get_num_threads(),
                    policies=ARMS,tariffs=T.tolist(),width=WIDTH,panels=PANELS)
    for name,obj in [('summary',stats),('versions',versions)]:
        save(folder/(name+'.json'),json.dumps(obj,indent=2,allow_nan=False)+'\n',verify)
    for name,table in [('lines',rows),('policies',details)]:
        f = io.StringIO()
        out = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator='\n')
        out.writeheader()
        out.writerows(table)
        save(folder/(name+'.csv'),f.getvalue(),verify)
    print({k:v for k,v in stats.items() if k != 'panels'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run(args.destination,args.verify,args.smoke)
