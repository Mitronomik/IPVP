"""B-depth-03. Variable feedback availability, paired worlds and one-shot internal budgets."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import platform
import sys
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'B-depth-01-20261229'
if not OLD.exists():
    OLD=ROOT/'depth'
sys.path.insert(0,str(OLD))
import depth as prev

SEEDS=tuple(range(43001,43014))
T=128
CHANNELS=('full','rare','late','both','none')
WORLDS=('switch','never','lasting')
ARMS=('net','blind','rule','best','one','two','four')
DELAYS=(0,0,6,6,0)
K=np.array([1,2,4])
PRICE=.010
OVERHEAD=PRICE*272/288
T95=2.178813
rng=prev.rng


def load_core(key):
    path=OLD/'results'/f'line{key}.npz'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert f'{digest}  results/{path.name}' in (OLD/'SHA256SUMS').read_text().splitlines()
    model=prev.Core()
    with np.load(path,allow_pickle=False) as a:
        model.load_state_dict({k:torch.tensor(a['core.'+k]) for k in model.state_dict()})
    return model.eval().requires_grad_(False),digest


def draw(seed,stage,n):
    r=rng(seed,stage)
    x,y=prev.draw(r,'base',n*T)
    x,y=x.reshape(n,T,-1),y.reshape(n,T)
    z=r.integers(2,size=y.shape,dtype=np.int8)
    rare=r.random(y.shape)<.25
    if stage in (1,2):
        flips=r.random(y.shape)<.03
        flips[:,0]=r.integers(2,size=n)
        bad=np.cumsum(flips,axis=1)%2==1
        return x,rare,np.where(bad,z,y)
    assert stage==11
    a=r.integers(32,41,size=n)
    b=a+r.integers(40,49,size=n)
    down=np.arange(T)>=a[:,None]
    active=down & (np.arange(T)<b[:,None])
    targets=np.stack((np.where(active,z,y),y,np.where(down,z,y)))
    return x,rare,targets,np.column_stack((a,b)).astype('int16')


def mask(rare,ch):
    if ch in (1,3):
        return rare
    return np.full_like(rare,ch!=4)


def history(p1,y,rare,ch):
    """Slot t holds only a message first delivered BEFORE action t, or a gap."""
    valid=mask(rare,ch)
    lag=1+DELAYS[ch]
    n,m=y.shape
    d=np.arange(m)
    ready=np.zeros((n,m,3),float)
    score=.25-(p1[:,:-lag].astype(float)-y[:,:-lag])**2
    ready[:,lag:,0]=valid[:,:-lag]
    ready[:,lag:,1]=ready[:,lag:,0]*score
    ready[:,lag:,2]=ready[:,lag:,0]*d[:-lag]
    acc=np.pad(ready.cumsum(axis=1),((0,0),(1,0),(0,0)))
    features=[]
    for span in (8,24):
        count,total,origin=np.moveaxis(acc[:,1:]-acc[:,np.maximum(0,d+1-span)],-1,0)
        divisor=np.maximum(1,count)
        features.extend((count/span,total/divisor,(d*count-origin)/(32*divisor)))
    return np.stack(features,-1).astype('float32')


def features(x,p1,h):
    return np.concatenate((np.abs(x[...,:8].astype('float32'))/7,
                           2*abs(p1[...,None]-.5),h),axis=-1)


def forecasts(core,x):
    return core(torch.Tensor(x.reshape(-1,11))).numpy().reshape(*x.shape[:2],3)


def value(p,y):
    return .25-(p.astype(float)-y[...,None])**2-PRICE*K


def mlp():
    return nn.Sequential(nn.Linear(15,16),nn.Tanh(),nn.Linear(16,2))


def fit(core,seed,episodes=384,steps=1200):
    x,rare,y=draw(seed,1,episodes)
    p=forecasts(core,x)
    v=value(p,y)
    table=torch.Tensor(np.stack([features(x,p[...,0],history(p[...,0],y,rare,j))
                                  for j in range(len(CHANNELS))]).reshape(-1,15))
    gain=torch.Tensor((v[...,1:]-v[...,:1]).reshape(-1,2))
    batches=rng(seed,3).integers(len(table),size=(steps,256))
    models=[]
    data={}
    for arm in ('net','blind'):
        torch.manual_seed(seed)
        m=mlp()
        opt=torch.optim.Adam(m.parameters(),lr=.005)
        losses=np.empty(steps,'float32')
        if arm=='blind':
            table[:,9:]=0
        for i,b in enumerate(batches):
            loss=(m(table[b])-gain[b%len(gain)]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses[i]=loss.item()
        models.append(m.eval().requires_grad_(False))
        data[arm+'_loss']=losses
        data.update({arm+'_'+k:v.numpy() for k,v in m.state_dict().items()})
    return models,data


def decide(net,x,p1,h):
    r=net(torch.Tensor(features(x,p1,h))).numpy()
    return np.concatenate((np.zeros_like(r[...,:1]),r),axis=-1).argmax(-1).astype('int8')


def threshold(h,p1,params):
    idx,cut,lo,hi=params
    c=np.abs(p1.astype(float)-.5)
    counts=(c<=lo).astype('int8')+(c<=hi).astype('int8')
    return (h[...,int(idx)]>=cut)*counts


def calibrate(core,seed,n=96):
    x,rare,y=draw(seed,2,n)
    p=forecasts(core,x)
    v=value(p,y)
    fixed=int(v.mean(axis=(0,1)).argmax())
    c=np.abs(p[...,0].astype(float)-.5).reshape(-1)
    cuts=np.r_[-1,np.arange(-6,7)/40]
    grid=np.arange(11)/20
    # Gain increments from 1 to 2 and from 2 to 4, over nested sets.
    inc=np.diff(v,axis=-1).reshape(-1,2)
    eligible=(c[:,None]<=grid)
    gain=(eligible[:,:,None]*inc[:,None,:]).reshape(len(c),-1)
    lo,hi=np.triu_indices(11)
    params=[]
    for j in range(len(CHANNELS)):
        h=history(p[...,0],y,rare,j).reshape(-1,6)
        accept=(h[:,[1,4],None].astype(float)>=cuts).reshape(len(c),-1)
        totals=(accept.T.astype(float) @ gain).reshape(-1,11,2)
        objectives=totals[:,hi,0]+totals[:,lo,1]
        a,b=np.unravel_index(objectives.argmax(),objectives.shape)
        params.append(([1,4][a//len(cuts)],cuts[a%len(cuts)],grid[lo[b]],grid[hi[b]]))
    return fixed,np.array(params)


def deliver_difference(y1,y2,rare,ch):
    lag=1+DELAYS[ch]
    diff=np.zeros_like(rare)
    diff[:,lag:]=((y1!=y2)&mask(rare,ch))[:,:-lag]
    return np.maximum.accumulate(diff,axis=1)


def line(seed,small=False):
    key=41001 if small else seed-2000
    core,digest=load_core(key)
    (net,blind),data=fit(core,seed,5,8) if small else fit(core,seed)
    fixed,params=calibrate(core,seed,3 if small else 96)
    x,rare,y,cuts=draw(seed,11,4 if small else 48)
    p=forecasts(core,x)
    p1=p[...,0]
    nohist=decide(blind,x,p1,np.zeros((*rare.shape,6),'float32'))
    choices=np.empty((5,3,*rare.shape,2),'int8')
    for ch in range(len(CHANNELS)):
        for w in range(len(WORLDS)):
            h=history(p1,y[w],rare,ch)
            choices[ch,w,...,0]=decide(net,x,p1,h)
            choices[ch,w,...,1]=threshold(h,p1,params[ch])
        for w in (1,2):
            common=~deliver_difference(y[0],y[w],rare,ch)
            assert np.array_equal(choices[ch,0][common],choices[ch,w][common])
    data.update(seed=np.array(seed),core_seed=np.array(key),core_sha=np.array(digest),
                x=x,rare=rare,y=y,cuts=cuts,p=p,choices=choices,blind=nohist,
                rule=params,fixed=np.array(fixed))
    return data


def metric(data,ch):
    a,b=data['cuts'].T.astype(int)
    ix=np.arange(len(a))[:,None]
    def window(v,t,width=8):
        return v[ix,t[:,None]+np.arange(width)].mean()
    q=data['choices'][ch]
    net=q[0,...,0]
    depth=K[net]
    rule=q[0,...,1]
    y=data['y']
    u=value(data['p'],y[0])
    def reward(k):
        return np.take_along_axis(u,k[...,None],-1)[...,0]
    net_score=reward(net)
    avg=net_score.mean()
    row=dict(seed=int(data['seed']),channel=CHANNELS[ch],net=avg,depth=depth.mean(),
             before=window(depth,a-8),down=window(depth,a+16),back=window(depth,b+16))
    for mode,t,w,sign in [('loss',a,1,-1),('restore',b,2,1)]:
        other=K[q[w,...,0]]
        exposed=deliver_difference(y[0],y[w],data['rare'],ch)
        for offset in (0,8,16):
            k=f'{mode}_{offset+1}'
            row[k]=window(depth,t+offset)
            row[k+'_pair']=sign*window(depth-other,t+offset)
        for n in (8,24):
            step=t+n-1
            row[f'{mode}_unseen{n}']=1-window(exposed,step,1)
            row[f'{mode}_same{n}']=window(depth==other,step,1)
    for name,m in [('blind',reward(data['blind'])),('rule',reward(rule)),('best',u[...,int(data['fixed'])]),
                   ('one',u[...,0]),('two',u[...,1]),('four',u[...,2])]:
        row['vs_'+name]=avg-m.mean()
    row['charged_vs_rule']=row['vs_rule']-OVERHEAD
    row['rule_depth']=K[rule].mean()
    row['passed']=int(row['before']>=1.8 and row['back']>=1.8 and row['down']<=1.8 and
                      min(row['loss_17_pair'],row['restore_17_pair'])>=.40 and
                      min(row['vs_blind'],row['vs_best'])>=.003)
    return row


def ci(z):
    x=np.array(z,float)
    assert x.shape==(13,)
    m=x.mean()
    half=T95*x.std(ddof=1)/np.sqrt(13)
    return [float(m),float(m-half),float(m+half)]


def combine(rows):
    summaries={}
    groups={}
    for k in CHANNELS:
        group=[r for r in rows if r['channel']==k]
        assert [r['seed'] for r in group]==list(SEEDS)
        groups[k]=group
        stats={name:ci([r[name] for r in group]) for name in group[0]
               if name not in ('seed','channel','passed')}
        n=sum(r['passed'] for r in group)
        passed=n>=10 and all(stats[key][1]>0 for key in ('loss_17_pair','restore_17_pair','vs_blind','vs_best'))
        summaries[k]=dict(passing=n,meets_criteria=passed,estimates=stats)
    contrast={}
    for k in CHANNELS[1:]:
        contrast[k]=ci([r['net']-s['net'] for r,s in zip(groups['full'],groups[k])])
    a=summaries['both']
    return dict(primary=a['meets_criteria'],beats_rule=a['meets_criteria'] and
                a['estimates']['charged_vs_rule'][1]>0,channels=summaries,full_minus=contrast)


def run(folder,verify=False):
    if not __debug__:
        raise ValueError('Keep Python assertions enabled')
    prev.setup()
    if not verify:
        folder.mkdir(exist_ok=False)
    rows=[]
    for s in SEEDS:
        path=folder/f'line{s}.npz'
        d=line(s)
        if verify:
            with np.load(path,allow_pickle=False) as z:
                assert set(d)==set(z.files)
                for key in d:
                    np.testing.assert_array_equal(z[key],d[key],strict=True,err_msg=key)
        else:
            with path.open('xb') as f:
                np.savez_compressed(f,**d)
        rows.extend(metric(d,ch) for ch in range(5))
        print(s,'verified' if verify else 'complete',flush=True)
    stats=combine(rows)
    versions=dict(python=platform.python_version(),machine=platform.machine(),
                  torch=str(torch.__version__),numpy=np.__version__,threads=torch.get_num_threads(),
                  channels=CHANNELS,worlds=WORLDS,delays=DELAYS)
    for name,body in [('summary',stats),('versions',versions)]:
        text=json.dumps(body,indent=2,allow_nan=False)+'\n'
        path=folder/(name+'.json')
        if verify:
            assert path.read_text()==text
        else:
            path.write_text(text)
    path=folder/'lines.csv'
    if verify:
        with path.open(newline='') as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows]
    else:
        with path.open('x',newline='') as f:
            out=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
    print('Primary',stats['primary'],'beats rule',stats['beats_rule'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    run(args.destination,args.verify)
