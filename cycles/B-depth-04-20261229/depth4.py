"""B-depth-04. One additional token can buy a fresh packet or computation."""
import argparse, csv, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

OLD=Path(__file__).resolve().parents[1]/'B-depth-01-20261229'
if not OLD.exists():
    OLD=OLD.parent/'depth'
sys.path.insert(0,str(OLD))
import depth as prev

SEEDS=tuple(range(44001,44014))
N=(65536,8192,8192,4096)
PRICE=.010
CONTROL=PRICE*192/288
T95=2.178813
rng=prev.rng
ARMS=('net','rule','O','C','I','no_C','no_I','paid_C','paid_I','random','fake')
SELECT=('I_over_C','C_over_I','I_over_fake')
ALL=('vs_random','vs_no_C','vs_no_I')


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
    x,y=prev.draw(r,'new' if stage==12 else 'base',n)
    offer=r.choice([1,3],size=n).astype('int8')
    fresh=(2*y[:,None]-1)*np.where(r.random((n,3))<.80,1,-1).astype('int8')
    fake=2*r.integers(2,size=(n,3),dtype='int8')-1
    return x,y,offer,fresh,fake


def first(core,z):
    return core.advance(z,core.start(z))


def observe(core,z,packet,offer):
    zz=z.clone()
    zz[:,0]+=torch.Tensor(offer)
    extra=(packet*(np.arange(3)<offer[:,None])).sum(1)
    zz[:,4]+=torch.Tensor(extra)
    return core.read(first(core,zz)).numpy()


def features(x,p,offer):
    return torch.Tensor(np.column_stack((np.abs(x[:,:8])/7,abs(p-.5)*2,offer/3)))


def execute(core,z,h,p,offer,pick,packet):
    # No label or unpurchased signs enter a prediction.
    pred=p.copy()
    c,i=np.flatnonzero(pick==1),np.flatnonzero(pick==2)
    if len(c):
        pred[c]=core.read(core.advance(z[c],h[c])).numpy()
    if len(i):
        pred[i]=observe(core,z[i],packet[i],offer[i])
    return pred


def network():
    return nn.Sequential(nn.Linear(10,16),nn.Tanh(),nn.Linear(16,2))


def fit(core,seed,n,steps):
    x,y,offer,fresh,_=draw(seed,1,n)
    z=torch.Tensor(x)
    h=first(core,z)
    p=core.read(h).numpy()
    action=rng(seed,4).integers(1,3,size=n,dtype=np.int8)
    q=execute(core,z,h,p,offer,action,fresh)
    inputs=features(x,p,offer)
    target=torch.Tensor((p.astype(float)-y)**2-(q.astype(float)-y)**2)
    idx=torch.LongTensor(action-1)
    torch.manual_seed(seed)
    net=network()
    opt=torch.optim.Adam(net.parameters(),lr=.006)
    loss=np.empty(steps,'float32')
    for j,batch in enumerate(rng(seed,3).integers(n,size=(steps,256))):
        out=net(inputs[batch]).gather(1,idx[batch,None]).flatten()
        err=(out-target[batch]).square().mean()
        opt.zero_grad()
        err.backward()
        opt.step()
        loss[j]=err.detach().item()
    arrays={'loss':loss,'train_actions':action,'train_digest':np.array(hashlib.sha256(
        b''.join(a.tobytes() for a in (x,y,offer,action,p,q))).hexdigest())}
    arrays.update({'model_'+k:v.numpy() for k,v in net.state_dict().items()})
    return net.eval().requires_grad_(False),arrays


def outcomes(core,z,h,p,y,offer,fresh):
    c=core.read(core.advance(z,h)).numpy()
    i=observe(core,z,fresh,offer)
    forecasts=np.column_stack((p,c,i))
    return forecasts, .25-(forecasts.astype(float)-y[:,None])**2-PRICE*np.array([1,2,2])


def threshold(x,p,offer,params):
    bound,c1,c3=params
    arm=np.where(abs(x[:,5])>=np.where(offer==1,c1,c3),1,2)
    return np.where(abs(p-.5)>bound,0,arm).astype('int8')


def calibrate(core,seed,n):
    x,y,offer,fresh,_=draw(seed,2,n)
    z=torch.Tensor(x)
    h=first(core,z)
    p=core.read(h).numpy()
    _,u=outcomes(core,z,h,p,y,offer,fresh)
    bounds=np.r_[-1,np.arange(21)/40]
    # Enumerate 22 x 9 x 9 thresholds with exact counts in each bin.
    scores=np.empty((len(bounds),9,9))
    gap=u[:,1]-u[:,2]
    for j,bound in enumerate(bounds):
        active=abs(p-.5)<=bound
        base=np.where(active,u[:,2],u[:,0]).sum()
        extras=[]
        for size in (1,3):
            use=active&(offer==size)
            sums=np.bincount(abs(x[use,5]),weights=gap[use],minlength=9)
            extras.append(sums[::-1].cumsum()[::-1])
        scores[j]=base+extras[0][:,None]+extras[1][None,:]
    j,c1,c3=np.unravel_index(scores.argmax(),scores.shape)
    return np.array([bounds[j],c1,c3]),scores/n


def choose(net,x,p,offer):
    gain=net(features(x,p,offer)).numpy()
    v=np.column_stack((np.zeros(len(x)),gain.astype(float)-PRICE))
    return v.argmax(1).astype('int8'),gain


def exam(core,net,params,seed,stage,n):
    x,y,offer,fresh,fake=draw(seed,stage,n)
    z=torch.Tensor(x)
    h=first(core,z)
    p=core.read(h).numpy()
    pick,gain=choose(net,x,p,offer)
    rule=threshold(x,p,offer,params)
    variants=np.stack([choose(net,x,p,np.full_like(offer,k))[0] for k in (1,3)],1)
    actual=execute(core,z,h,p,offer,pick,fresh)
    placebo=execute(core,z,h,p,offer,pick,fake)
    forecasts,u=outcomes(core,z,h,p,y,offer,fresh)
    rows=np.arange(n)
    np.testing.assert_allclose(actual,forecasts[rows,pick],rtol=0,atol=2e-6)
    paid=pick!=0
    pure=(0*pick,0*pick+1,0*pick+2)
    choices=np.stack([pick,rule,*pure,2*(gain[:,1].astype(float)>PRICE),
                      gain[:,0].astype(float)>PRICE,paid,2*paid],1).astype('int8')
    rewards=u[rows[:,None],choices]
    r=rng(seed,stage+10)
    random=np.empty(128)
    assignment=pick.copy()
    for j in range(len(random)):
        assignment[paid]=r.permutation(pick[paid])
        random[j]=u[rows,assignment].mean()
    fake_u=.25-(placebo.astype(float)-y)**2-PRICE*(1+paid.astype(int))
    np.testing.assert_allclose(fake_u[~(pick==2)],rewards[pick!=2,0],rtol=0,atol=3e-6)
    averages=np.r_[rewards.mean(0),random.mean(),fake_u.mean()]
    u0=averages[0]
    row=dict(seed=seed,panel='base' if stage==11 else 'new',n=n,
             O=(pick==0).mean(),C=(pick==1).mean(),I=(pick==2).mean(),
             I_one=(variants[:,0]==2).mean(),I_three=(variants[:,1]==2).mean(),
             size_response=float((variants[:,1]==2).mean()-(variants[:,0]==2).mean()),
             net=u0,rule=averages[1],rule_pay=(rule>0).mean())
    for name,val in zip(ARMS[1:],averages[1:]):
        row['vs_'+name]=u0-val
    row['charged_vs_rule']=row['vs_rule']-CONTROL
    row['price_vs_rule']=row['vs_rule']-PRICE*(row['I']-(rule==2).mean())
    row['price_net']=u0-PRICE*row['I']
    for name,ids,diff in ((SELECT[0],pick==2,u[:,2]-u[:,1]),(SELECT[1],pick==1,u[:,1]-u[:,2]),
                          (SELECT[2],pick==2,u[:,2]-fake_u)):
        row[name]=float(diff[ids].mean()) if ids.any() else None
    good=min(row[k] for k in ('O','C','I'))>=.10 and row['size_response']>=.05
    good=good and row['I_over_C']>=.010 and row['C_over_I']>=.010 and row['I_over_fake']>=.020
    row['passed']=int(good and row['vs_random']>=.005 and min(row['vs_no_C'],row['vs_no_I'])>=.002)
    data=dict(x=x,y=y,offer=offer,fresh=fresh,fake=fake,p=forecasts,gain=gain,actual=actual,
              placebo=placebo,choices=choices,variants=variants,random=random)
    return row,data


def ci(z):
    if any(v is None for v in z):
        return None
    x=np.array(z,float)
    half=T95*x.std(ddof=1)/np.sqrt(len(x))
    return [float(x.mean()),float(x.mean()-half),float(x.mean()+half)]


def combine(rows):
    out={}
    for panel in ('base','new'):
        group=[r for r in rows if r['panel']==panel]
        estimates={k:ci([r[k] for r in group]) for k in group[0] if k not in ('seed','panel','n','passed')}
        n=sum(r['passed'] for r in group)
        primary=n>=10 and all(estimates[k] is not None and estimates[k][1]>0 for k in SELECT+ALL)
        out[panel]=dict(passing=n,meets_criteria=primary,estimates=estimates)
    ok=out['base']['meets_criteria']
    return dict(primary=ok,beats_rule=ok and out['base']['estimates']['charged_vs_rule'][1]>0,
                panels=out)


def line(seed,small=False):
    key=41001 if small else seed-3000
    core,digest=load_core(key)
    net,d=fit(core,seed,1024 if small else N[0],20 if small else 1200)
    params,scores=calibrate(core,seed,256 if small else N[1])
    d.update(key=np.array(key),digest=np.array(digest),seed=np.array(seed),params=params,scores=scores)
    rows=[]
    for stage,n in ((11,N[2]),(12,N[3])):
        row,block=exam(core,net,params,seed,stage,256 if small else n)
        rows.append(row)
        d.update({row['panel']+'_'+k:v for k,v in block.items()})
    return rows,d


def run(folder,verify):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not verify:
        folder.mkdir(exist_ok=False)
    prev.setup()
    rows=[]
    for seed in SEEDS:
        values,d=line(seed)
        path=folder/f'line{seed}.npz'
        if verify:
            with np.load(path,allow_pickle=False) as ref:
                assert set(d)==set(ref.files)
                for k,v in d.items():
                    np.testing.assert_array_equal(v,ref[k],strict=True)
        else:
            with path.open('xb') as f:
                np.savez_compressed(f,**d)
        rows.extend(values)
        print(seed,'verified' if verify else 'complete',flush=True)
    stats=combine(rows)
    versions=dict(python=platform.python_version(),machine=platform.machine(),
                  torch=str(torch.__version__),numpy=np.__version__,threads=torch.get_num_threads(),
                  policies=ARMS,control_charge=CONTROL)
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
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in rows]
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
