"""B-depth-02. Frozen B-depth-01 cores, paired adaptive stopping after 1 and 2 passes."""
from pathlib import Path
import sys
import argparse
import hashlib
import csv
import json
import platform

import torch
from torch import nn
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'B-depth-01-20261229'
if not OLD.exists():
    OLD = HERE.parent / 'depth'  # sibling in the local staging tree
sys.path.insert(0, str(OLD))
import depth as prev

SEEDS = tuple(range(42001, 42014))
PANELS = ('switch','never','lasting','iid')
ARMS = ('seq','once','masked','nohist','sham','threshold','best','k1','k2','k4','random')
MODS = ('seq','masked','nohist')
K = np.array([1,2,4])
PRICE = .010
TICKS = 80
T95 = 2.178813
rng = prev.rng


def load_core(seed):
    path = OLD/'results'/f'line{seed-1000}.npz'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lines = (OLD/'SHA256SUMS').read_text().splitlines()
    assert any(line.split()==[digest,'results/'+path.name] for line in lines),path.name
    model = prev.Core()
    with np.load(path,allow_pickle=False) as data:
        model.load_state_dict({k:torch.tensor(data['core.'+k]) for k in model.state_dict()})
    return model.eval().requires_grad_(False), digest


def worlds(seed, stage, episodes):
    r = rng(seed,stage)
    m = episodes*TICKS
    x,y = prev.draw(r,'base',m)
    x = x.reshape(episodes,TICKS,-1)
    y = y.reshape(episodes,TICKS)
    fake = r.integers(2,size=y.shape,dtype=np.int8)
    if stage <= 3:
        flips = (r.random(y.shape)<.045)
        flips[:,0] = r.integers(2,size=episodes)
        bad = np.cumsum(flips,axis=1)%2==1
        return x, np.where(bad,fake,y)
    assert stage in (11,12)
    start = r.integers(18,29,size=episodes)
    end = start + r.integers(22,35,size=episodes)
    a = np.arange(TICKS)[None,:]
    down = a>=start[:,None]
    bad = down & (a<end[:,None])
    cuts = np.column_stack((start,end)).astype(np.int8)
    if stage == 11:
        return x,cuts,dict(switch=np.where(bad,fake,y), never=y,
                            lasting=np.where(down,fake,y))
    n = x[:,:,:4]
    independent = (2*r.binomial(n,.5)-n).astype(np.int8)
    x[:,:,4:8] = np.where(bad[:,:,None],independent,x[:,:,4:8])
    return x,cuts,dict(iid=y)


def raw_forecasts(core,x):
    return core(torch.Tensor(x.reshape(-1,11))).numpy().reshape(*x.shape[:2],3)


def histories(p1,y):
    # Exclusive prefix; current and later targets are invisible at the decision point.
    evidence = .25 - (p1.astype(np.float64)-y)**2
    acc = np.column_stack((np.zeros(len(y)),evidence.cumsum(1)))
    t = np.arange(y.shape[1])
    hist = []
    for span in (4,12):
        start = np.maximum(0,t-span)
        n = t - start
        hist.append((acc[:,t]-acc[:,start])/np.maximum(n,1))
        hist.append(np.broadcast_to(n/span,y.shape))
    return np.stack(hist,axis=-1).astype(np.float32)


def features(x,p1,h,nohist=False):
    return np.concatenate((np.abs(x[...,:8].astype(np.float32))/7,
                           2*abs(p1[...,None]-.5),
                           h if not nohist else np.zeros_like(h)),axis=-1)


def more(f,p2,mask=False):
    return np.concatenate((f,np.zeros_like(p2[...,None]) if mask
                           else 2*abs(p2[...,None]-.5)),axis=-1)


def utility(p,y):
    return .25 - (p.astype(np.float64)-y[...,None])**2 - PRICE*K


def mlp(width,out):
    return nn.Sequential(nn.Linear(width,16),nn.Tanh(),nn.Linear(16,out))


def train(model,x,y,idx):
    x = torch.Tensor(x.reshape(-1,x.shape[-1]))
    y = torch.Tensor(y.reshape(-1,y.shape[-1]))
    opt = torch.optim.Adam(model.parameters(),lr=.008)
    history = np.empty(len(idx),np.float32)
    for i,b in enumerate(idx):
        loss = (model(x[b])-y[b]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        history[i] = loss.item()
    return model.eval().requires_grad_(False),history


def fit(core,seed,episodes=256,steps=600):
    controls = {}
    saved = {}
    for stage in (1,2):
        x,y = worlds(seed,stage,episodes)
        p = raw_forecasts(core,x)
        v = utility(p,y)
        h = histories(p[:,:,0],y)
        batches = rng(seed,stage+4).integers(len(x)*TICKS,size=(steps,128))
        for mode in MODS:
            torch.manual_seed(seed+100000*stage)
            f = features(x,p[:,:,0],h,mode=='nohist')
            f2 = more(f,p[:,:,1],mode=='masked')
            if stage==1:
                z = f2
                target = (v[:,:,2]-v[:,:,1])[...,None]
            else:
                second = controls[mode][0]
                keep_going = second(torch.Tensor(f2)).numpy()[...,0]>0
                next_value = np.where(keep_going,v[:,:,2],v[:,:,1])
                target = np.stack((next_value,v[:,:,1],v[:,:,2]),axis=-1)-v[:,:,:1]
                z = f
            m,loss = train(mlp(z.shape[-1],target.shape[-1]),z,target,batches)
            controls.setdefault(mode,[]).append(m)
            key = f'{mode}_stage{stage}'
            saved[key+'_loss']=loss
            for k,tensor in m.state_dict().items():
                saved[key+'_'+k]=tensor.numpy()
    return controls,saved


def rule(h,p,params):
    idx,cut,t1,t2=params
    first = (h[...,int(idx)] >= cut) & (abs(p[...,0]-.5)<=t1)
    return (first.astype(np.int8)+(first & (abs(p[...,1]-.5)<=t2)).astype(np.int8))


def get(v,assignment):
    return np.take_along_axis(v,assignment[...,None],axis=-1)[...,0]


def calibrate(core,seed,episodes=64):
    x,y = worlds(seed,3,episodes)
    p = raw_forecasts(core,x)
    v = utility(p,y)
    h = histories(p[...,0],y)
    fixed = int(v.mean((0,1)).argmax())
    grid = np.arange(11)/20
    candidates = [(i,cut,t1,t2) for i in (0,2) for cut in (-1,-.075,-.025,0,.025,.075,.125)
                  for t1 in grid for t2 in grid]
    best = max(candidates,key=lambda c:get(v,rule(h,p,c)).mean())
    return fixed,best


def act(core,pair,x,h,mode):
    """Run only the selected steps. Receives no label, mask of world states, time or future."""
    z=torch.Tensor(x.reshape(-1,11))
    second,first=pair
    state=core.advance(z,core.start(z))
    p=core.read(state).numpy()
    f=features(z.numpy(),p,h.reshape(len(p),4),mode=='nohist')
    value=first(torch.Tensor(f)).numpy()
    assigned=(value[:,0]>0).astype(np.int8)
    once=np.column_stack((np.zeros(len(z)),value[:,1:])).argmax(1).astype(np.int8)
    active=np.flatnonzero(assigned)
    if active.size:
        state[active]=core.advance(z[active],state[active])
        p[active]=core.read(state[active]).numpy()
        f2=more(f[active],p[active],mode=='masked')
        stay=second(torch.Tensor(f2)).numpy()[:,0]>0
        long=active[stay]
        if long.size:
            assigned[long]=2
            for _ in range(2):
                state[long]=core.advance(z[long],state[long])
            p[long]=core.read(state[long]).numpy()
    return (assigned.reshape(x.shape[:-1]),once.reshape(x.shape[:-1]),
            p.reshape(x.shape[:-1]))


def select(core,controls,x,h,sham_h,p,fixed,cuts):
    decisions={}
    for mode in MODS:
        a,once,used=act(core,controls[mode],x,h,mode)
        np.testing.assert_allclose(used,get(p,a),rtol=0,atol=2e-6)
        decisions[mode]=a
        if mode=='seq':
            decisions['once']=once
            actual=used
    decisions['sham']=act(core,controls['seq'],x,sham_h,'seq')[0]
    decisions['threshold']=rule(h,p,cuts)
    for name,i in zip(('best','k1','k2','k4'),(fixed,0,1,2)):
        decisions[name]=np.full(h.shape[:2],i,np.int8)
    return decisions,actual


def lottery(seed,stage,a,v):
    r=rng(seed,stage)
    shuffled=np.stack([r.permuted(a,axis=1) for _ in range(64)])
    assert np.all(np.sort(shuffled,axis=2)==np.sort(a,axis=1))
    mean_reward=np.take_along_axis(v[None],shuffled[...,None],axis=3)[...,0].mean(0)
    return mean_reward,K[shuffled].mean(0)


def windows(cuts):
    t=np.arange(TICKS)
    start=cuts[:,0,None].astype(int)
    end=cuts[:,1,None].astype(int)
    out={'all':np.ones((len(cuts),TICKS),bool)}
    for name,lo in (('pre',start-8),('loss0',start),('loss',start+8),
                    ('back0',end),('back',end+8)):
        out[name]=(t>=lo)&(t<lo+8)
        assert np.all(out[name].sum(1)==8)
    return out


def evaluate(seed,mode,decisions,outcomes,cuts):
    rows=[]
    for arm in ARMS:
        if arm=='random':
            net,passes=lottery(seed,22 if mode=='iid' else 21,decisions['seq'],outcomes)
        else:
            ids=decisions[arm]
            net=get(outcomes,ids)
            passes=K[ids]
        for name,mask in windows(cuts).items():
            rows.append(dict(seed=seed,panel=mode,arm=arm,window=name,
                         net=net[mask].mean(),depth=passes[mask].mean()))
    return rows


def line(seed,small=False):
    core,sha=load_core(seed)
    models,data=fit(core,seed,4,5) if small else fit(core,seed)
    data['source']=np.array(sha)
    fixed,params=calibrate(core,seed,3 if small else 64)
    data['calibration']=np.array([fixed,*params])
    rows=[]
    for stage,n in ((11,32),(12,16)):
        x,cuts,labels=worlds(seed,stage,3 if small else n)
        p=raw_forecasts(core,x)
        base='main' if stage==11 else 'independent'
        data[base+'_x']=x
        data[base+'_p']=p
        data[base+'_cuts']=cuts
        # The sham arm is a replay intervention. In the independent-noise panel
        # its identical-history placeholder is excluded from interpretation.
        sham=histories(p[...,0],labels['never' if stage==11 else 'iid'])
        for mode,y in labels.items():
            h=histories(p[...,0],y)
            decisions,actual=select(core,models,x,h,sham,p,fixed,params)
            data[mode+'_y']=y
            data[mode+'_actual']=actual
            data[mode+'_choices']=np.stack([decisions[k] for k in ARMS[:-1]],axis=-1)
            rows.extend(evaluate(seed,mode,decisions,utility(p,y),cuts))
    return rows,data


def contrasts(rows):
    a={(r['panel'],r['arm'],r['window']):r for r in rows}
    def dep(w,panel='switch',arm='seq'):
        return float(a[panel,arm,w]['depth'])
    def gain(arm,w='all',panel='switch'):
        return float(a[panel,'seq',w]['net'])-float(a[panel,arm,w]['net'])
    # 13*16+16*3 MAC for the first network, 14*16+16 for the second.
    # Both one-shot and sequential call the entire shared first network.
    m=dict(seed=int(rows[0]['seed']),before=dep('pre'),down=dep('loss'),restored=dep('back'),
           reduce=dep('loss','never')-dep('loss'),resume=dep('back')-dep('back','lasting'),
           loss_vs4=gain('k4','loss'),back_vs1=gain('k1','back'),
           vs_historyless=gain('nohist'),vs_fixed=gain('best'),vs_once=gain('once'),
           vs_masked=gain('masked'),vs_rule=gain('threshold'),vs_sham=gain('sham'),
           vs_random=gain('random'),early_down=dep('loss0'),early_back=dep('back0'),
           noise_depth=dep('loss','iid'),noise_vs1=gain('k1','loss','iid'),
           noise_back=dep('back','iid'))
    m['passed']=int(m['before']>=2 and m['restored']>=2 and m['down']<=1.75
                    and min(m['reduce'],m['resume'])>=.75 and min(m['loss_vs4'],m['back_vs1'])>=.03
                    and min(m['vs_historyless'],m['vs_fixed'])>=.005)
    return m


def cost_adjustments(record,seq):
    extra=PRICE*240/288*np.mean(seq>0)
    record['charged_vs_once']=record['vs_once']-extra
    record['charged_vs_rule']=record['vs_rule']-extra-PRICE*256/288


def summary(records):
    assert [int(r['seed']) for r in records]==list(SEEDS)
    out={}
    for k in records[0]:
        if k not in ('seed','passed'):
            x=np.array([float(r[k]) for r in records])
            m=x.mean()
            h=T95*x.std(ddof=1)/np.sqrt(len(x))
            out[k]=[float(m),float(m-h),float(m+h)]
    n=sum(int(r['passed']) for r in records)
    primary=n>=10 and all(out[k][1]>0 for k in ('reduce','resume','vs_historyless','vs_fixed'))
    extra=primary and all(out[k][1]>0 for k in ('vs_once','vs_masked','vs_rule'))
    return dict(passing=n,primary=primary,second_decision=extra,estimates=out)


def dump(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    folder=parser.parse_args().destination
    if not __debug__:
        raise RuntimeError('Run without -O')
    folder.mkdir(exist_ok=False)
    prev.setup()
    allrows,records=[],[]
    for seed in SEEDS:
        rows,arrays=line(seed)
        record=contrasts(rows)
        cost_adjustments(record,arrays['switch_choices'][...,0])
        records.append(record)
        allrows.extend(rows)
        np.savez_compressed(folder/f'line{seed}.npz',**arrays)
        print(seed,'complete',flush=True)
    dump(folder/'windows.csv',allrows)
    dump(folder/'lines.csv',records)
    versions=dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),
                  machine=platform.machine(),os=platform.system())
    report=summary(records)
    for k,v in (('versions',versions),('summary',report)):
        (folder/f'{k}.json').write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    print(report['passing'], report['primary'],report['second_decision'])


if __name__=='__main__':
    main()
