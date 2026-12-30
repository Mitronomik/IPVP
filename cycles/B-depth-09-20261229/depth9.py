"""B-depth-09. Separate first purchase and resource decisions."""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

OLD = Path(__file__).resolve().parents[1] / 'B-depth-08-20261229'
if not OLD.exists():
    OLD = OLD.parent / 'depth8'
sys.path.insert(0, str(OLD))
import depth8 as d8

d4, d5, d6 = d8.d4, d8.d5, d8.d6
SEEDS = tuple(range(49001, 49014))
PANELS = d8.PANELS

ARMS = ('split', 'teacher', 'direct', 'rule', 'force_first', 'force_second',
        'O', 'blind', 'joint', 'flat', 'weighted', 'full', 'force_C', 'force_I',
        'joint_pay', 'joint_offer')
WIDTH = dict(split=4, teacher=24, direct=4, rule=0, O=0, joint=4, flat=4, weighted=4, full=4)
TRAIN = ('split','joint',*d8.TRAIN)
T = d5.TARIFFS
observations = d8.observations


def targets(values):
    c,i = values.unbind(1)
    return torch.stack((torch.maximum(c,i), c-i),1)


def train(core, teachers, seed, n=65536, steps=1800):
    nets, state = d8.train(core,teachers,seed,n,steps)
    x,y,offer,fresh = observations(seed,2,n)
    p = d5.forecast(core,x,offer,fresh)
    rng = d5.rng(seed,22)
    a = rng.integers(1,3,size=n,dtype=np.int8)
    price = rng.uniform(0,.1,size=n)
    batch = d5.rng(seed,32).integers(n,size=(steps,256))
    inp = d5.before(x,p[:,0],offer,price)
    soft = teachers[0](inp)
    # Check the logged subset, observations, prices and minibatches against -08.
    logged = soft.gather(1,torch.LongTensor(a-1)[:,None]).flatten()
    assert state['first_digest'] == d5.digest(x,y,offer,fresh,p,a,price,batch,logged.numpy())
    for arm, labels in (('split',targets(soft)),('joint',soft)):
        _, fixed = d8.penalty_weights(labels)
        torch.manual_seed(seed*10+2)
        net = d6.model(4,'first')
        optimizer = torch.optim.Adam(net.parameters(),lr=.005)
        losses = np.empty(steps,dtype=np.float32)
        for i,b in enumerate(batch):
            loss = d8.objective(net(inp[b]),labels[b],fixed[b])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses[i] = loss.detach().item()
        nets[arm] = net.eval().requires_grad_(False), nets['flat'][1]
        tag = arm+'_first_'
        state[tag+'loss'] = losses
        state[tag+'target_digest'] = d5.digest(labels.numpy())
        state[tag+'flat_weight'] = np.array(fixed.max().item())
        state[tag+'in_band'] = np.array(int((fixed>0).sum()))
        state.update({tag+k:v.numpy() for k,v in net.state_dict().items()})
        # Store a copy to support the standard paired network loader.
        state.update({arm+'_second_'+k:v.numpy() for k,v in nets[arm][1].state_dict().items()})
    return nets,state


def decode(scores,split):
    if split:
        return scores[:,0]>0,np.where(scores[:,1]>=0,1,2).astype('int8')
    return scores.max(1)>0,(scores.argmax(1)+1).astype('int8')


def decisions(nets,params,x,offer,p):
    plans, proposals, joint_proposals, mandatory = [],[],[],[]
    for j,t in enumerate(T):
        f = d5.before(x,p[:,0],offer,t)
        pay,prop = decode(nets['split'][0](f).numpy(),True)
        other,alt = decode(nets['joint'][0](f).numpy(),False)
        proposals.append(prop)
        joint_proposals.append(alt)
        # Potential outcomes use the same second controller, each observing
        # only its own purchased forecast. Selection is fixed before this call.
        pair = []
        for v in (1,2):
            a = np.full(len(x),v,dtype='int8')
            g = d5.after(f,p[:,0],a,p[:,v])
            again = nets['flat'][1](g).numpy().ravel()>0
            pair.append(np.where(again,3,a))
        mandatory.append(np.column_stack(pair))
        chosen = np.where(prop==1,*pair)
        other_chosen = np.where(alt==1,*pair)
        actions = dict(split=pay*chosen,joint=other*other_chosen,force_first=chosen,
                       force_second=pay*3,O=pay*0,force_C=pay*pair[0],force_I=pay*pair[1],
                       joint_pay=other*chosen,joint_offer=pay*other_chosen,
                       rule=d6.rule(x,offer,p,params[j]))
        for arm in (*d8.TRAIN,'teacher'):
            plan,_ = d5.choose(*nets[arm],x,p,offer,t)
            actions[arm] = plan[:,0]
        plans.append(actions)
    for actions in plans:
        actions['blind'] = plans[1]['split']
    choices = np.stack([np.column_stack([v[k] for k in ARMS]) for v in plans],axis=1)
    return (choices.astype('int8'), np.stack(proposals,axis=1),
            np.stack(joint_proposals,axis=1), np.stack(mandatory,axis=1).astype('int8'))


def summarize(seed, panel, y, p, choices, proposal, mandatory):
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

    m,f = metrics['split'], metrics['joint']
    row.update(split_gain=m['reward']-f['reward'], less_excess=f['excess']-m['excess'],
               mse_change=m['mse']-f['mse'], charge_gain=m['charged']-f['charged'],
               charged_vs_rule=m['charged']-metrics['rule']['charged'])
    for i,arm in enumerate(ARMS[8:],8):
        row['vs_'+arm] = (u[:,:,0]-u[:,:,i]).mean()
    forced = p[np.arange(len(y))[:,None,None],mandatory].astype(float)
    mandatory_u = .24-(forced-y[:,None,None])**2-d5.K[mandatory]*T[None,:,None]
    for i,tag in enumerate(('C','I')):
        row['paid_'+tag] = int(((choices[:,:,0]>0)&(proposal==i+1)).sum())
        row['mandatory_vs_'+tag] = (u[:,:,4]-mandatory_u[:,:,i]).mean()
    row['both'] = int(row['passed'] and min(row['paid_C'],row['paid_I'])>=200)
    for j,tag in enumerate(('low','mid','high')):
        row['split_gain_'+tag] = (u[:,j,0]-u[:,j,8]).mean()
        row['less_excess_'+tag] = (np.maximum(0,quota[:,j,8]-quota[:,j,1])-
                                   np.maximum(0,quota[:,j,0]-quota[:,j,1])).mean()
    return row,list(metrics.values())


def combine(rows):
    panels = {}
    for panel,_,_ in PANELS:
        group = [r for r in rows if r['panel'] == panel]
        assert [r['seed'] for r in group] == list(SEEDS)
        stats = {k:d4.ci([r[k] for r in group]) for k in group[0]
                 if k not in ('seed','panel','n','passed','both')}
        count = sum(r['passed'] for r in group)
        preserved = (count >= 10 and stats['vs_teacher'][1] > -.002 and
                     all(stats[k][1] > 0 for k in ('vs_O','vs_force_first','vs_force_second',
                                                   'vs_random','vs_blind','charged_vs_teacher')))
        panels[panel] = dict(passing=count,both=sum(r['both'] for r in group),preserved=preserved,estimates=stats)
    h = panels['held']['estimates']

    checks = dict(preserved=panels['held']['preserved'], paid_both=panels['held']['both']>=10,
                  useful_C=h['vs_force_I'][1]>0, useful_I=h['vs_force_C'][1]>0)
    primary = all(checks.values())
    checks.update(gain=h['split_gain'][1]>0, less_excess=h['less_excess'][1]>0,
                  accuracy_guard=h['mse_change'][2]<.002,
                  base_guard=panels['base']['estimates']['split_gain'][1]>-.002)
    additional = {k:h[k][1]>0 for k in ('vs_flat','vs_weighted','vs_direct','charged_vs_rule')}
    return dict(primary=primary,separation=all(checks.values()),checks=checks,
                additional=additional,panels=panels)


def line(seed, small=False):
    key = 41001 if small else seed-8000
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
        choices,proposal,joint_proposal,mandatory = decisions(nets,params,x,offer,p)
        row,extra = summarize(seed,panel,y,p,choices,proposal,mandatory)
        rows.append(row)
        details.extend(extra)
        block = dict(x=x,y=y,offer=offer,fresh=fresh,p=p,choices=choices,proposal=proposal,
                     joint_proposal=joint_proposal,both_forced=mandatory)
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
    for seed in ((949010,) if smoke else SEEDS):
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
