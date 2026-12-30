"""B-depth-08. Loss-sensitive teaching near a purchasing boundary."""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

OLD = Path(__file__).resolve().parents[1] / 'B-depth-07-20261229'
if not OLD.exists():
    OLD = OLD.parent / 'depth7'
sys.path.insert(0, str(OLD))
import depth7 as d7

d4, d5, d6 = d7.d4, d7.d5, d7.d6
SEEDS = tuple(range(48001, 48014))
PANELS = d7.PANELS
ARMS = ('weighted', 'teacher', 'direct', 'rule', 'force_first', 'force_second',
        'O', 'blind', 'full', 'flat')
WIDTH = dict(weighted=4, teacher=24, direct=4, rule=0, O=0, full=4, flat=4)
TRAIN = ('weighted', 'full', 'flat', 'direct')
T = d5.TARIFFS
observations = d7.observations


def penalty_weights(t):
    # The flat control matches the mean weight over the entire training band.
    v = t.abs()
    active = (v > 0) & (v <= .03)
    w = v*active
    return w, active*(w.sum()/active.sum().clamp(min=1))


def objective(s,t,weight=None):
    raw = (s-t).square()
    if weight is not None:
        raw = raw+.04*weight*torch.nn.functional.softplus(-t.sign()*s/.01)
    return raw.mean()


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

        w,fixed = penalty_weights(soft)
        weights = {'weighted': w, 'flat': fixed}
        state[name+'_in_band'] = np.array(int((w>0).sum()))
        state[name+'_flat_weight'] = np.array(fixed.max().item())
        state[name+'_weight_digest'] = d5.digest(w.numpy(),fixed.numpy())
        state[name+'_digest'] = d5.digest(x,y,offer,fresh,p,a,price,batch,soft.numpy())
        state[name+'_action'] = a
        for arm, nets in systems.items():

            weights_arm = weights.get(arm)
            if arm=='direct':
                if stage==1:
                    target = u[:,3]-u[idx,a]
                else:
                    end = np.where(nets['second'](g).numpy().ravel()>0,3,a)
                    target = u[idx,end]-u[:,0]
                labels = torch.Tensor(target)
            else:
                labels = soft
            torch.manual_seed(seed*10+stage)
            net = d6.model(4,name)
            optimizer = torch.optim.Adam(net.parameters(),lr=.005)
            losses = np.empty(steps, dtype=np.float32)
            for i,b in enumerate(batch):
                out = net(inp[b]).gather(1,cols[b,None]).flatten()
                loss = objective(out,labels[b],None if weights_arm is None else weights_arm[b])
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
    for j,t in enumerate(T):
        actions = {}
        for arm, pair in nets.items():
            plan, prop = d5.choose(*pair, x, p, offer, t)
            actions[arm] = plan[:,0]
            if arm == 'weighted':
                proposals.append(prop)
                actions.update(force_first=plan[:,1],force_second=plan[:,2],O=plan[:,4])
        actions['rule'] = d6.rule(x,offer,p,params[j])
        plans.append(actions)
    for actions in plans:
        actions['blind'] = plans[1]['weighted']
    choices = np.stack([np.column_stack([v[k] for k in ARMS]) for v in plans],axis=1)
    return choices.astype('int8'), np.stack(proposals,axis=1)


def summarize(seed, panel, y, p, choices, proposal):
    # The first eight columns exactly match the control order of round 06.
    original = d6.summarize(seed,panel,y,p,choices[:,:,:8],proposal)
    row = {k:v for k,v in original.items() if not k.startswith(('mac_', 'reward_', 'charged_'))}
    row['mac_ratio'] = original['mac_ratio']
    row['charged_vs_teacher'] = original['charged_vs_teacher']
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
    m,f = metrics['weighted'], metrics['full']

    row.update(weighted_gain=m['reward']-f['reward'], less_excess=f['excess']-m['excess'],
               mse_change=m['mse']-f['mse'], charge_gain=m['charged']-f['charged'],
               vs_flat=m['reward']-metrics['flat']['reward'],
               charged_vs_rule=m['charged']-metrics['rule']['charged'])
    for j,tag in enumerate(('low','mid','high')):
        row['weighted_gain_'+tag] = (u[:,j,0]-u[:,j,8]).mean()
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
    checks = dict(preserved=panels['held']['preserved'], gain=h['weighted_gain'][1] > 0,
                  less_excess=h['less_excess'][1] > 0, accuracy_guard=h['mse_change'][2] < .002,
                  base_guard=panels['base']['estimates']['weighted_gain'][1] > -.002)

    primary = all(checks.values())
    additional = {k:h[k][1] > 0 for k in ('vs_flat','vs_direct','charged_vs_rule')}
    return dict(primary=primary,checks=checks,additional=additional,panels=panels,
                weighting=primary and additional['vs_flat'])


def line(seed, small=False):
    key = 41001 if small else seed-7000
    core,hc = d4.load_core(key)
    mentor,params,ht = d6.teacher(key+4000)
    nets,data = train(core,mentor,seed,1024,20) if small else train(core,mentor,seed)
    nets.update(teacher=mentor)
    data.update(seed=np.array(seed),key=np.array(key),params=params,tariffs=T,
                core_digest=np.array(hc),teacher_digest=np.array(ht))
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
    for seed in ((948010,) if smoke else SEEDS):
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
