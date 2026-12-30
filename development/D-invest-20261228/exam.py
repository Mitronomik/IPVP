"""Finite exam. Forward mass propagation and a separate ideal observer."""
from agent import *
from anchor import OLD,check
import csv,itertools
OUT=Path('results')
def write(name,rows):
    with open(OUT/(name+'.csv'),'w') as f:
        c=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        c.writeheader();c.writerows(rows)
def schedule(H=10):
    return np.array(list(itertools.product(np.arange(15,39.25,.5)/100,(0.,.25,.50,.75,1.),(0.,1.))))
def locations(H):
    st=table(H)
    idx=np.full((H+1,H,H),-1,dtype=int)
    idx[tuple(st.T)]=np.arange(len(st))
    return st,idx
def ideal(cfg,H,st,idx):
    # Only for comparison against the actor. Never in training or action selection.
    costs=np.zeros((len(cfg),len(st),2))
    a,r,steady=cfg.T
    for i,(h,w,f) in enumerate(st):
        good=9.**w/(9.**w+5.**(w+f))
        b=np.where(steady==1,.5-.4*good,.3)
        qa=a.copy();qb=b.copy()
        if h>1:
            same=costs[:,idx[h-1,w,f]].min(1)
            succ=costs[:,idx[h-1,w+1,f]].min(1)
            err=costs[:,idx[h-1,w,f+1]].min(1)
            qa+=same
            qb+=(1-r)*same+r*((1-b)*succ+b*err)
        costs[:,i,0]=qa
        costs[:,i,1]=qb
    return costs
def propagate(policy,cfg,H,idx,first=None,sham=False):
    """Evolve two hidden qualities separately. Return reach probabilities and step risks."""
    a,r,fixed=cfg.T
    q=np.where(fixed[None,:]==1,np.array([.1,.5])[:,None],.30)
    observed=np.full_like(q,.3) if sham else q
    mass=np.ones((2,len(cfg),1))
    actions=[];risk=[];visits=[]
    for t in range(H):
        n=mass.shape[2]
        assert np.allclose(mass.sum(2),1.,rtol=0,atol=5e-14)
        visits.append(mass.copy())
        h=H-t
        depth=np.repeat(np.arange(t+1),np.arange(1,t+2))
        w=np.arange(n)-depth*(depth+1)//2
        f=depth-w
        ix=idx[h,w,f]
        assert (ix>=0).all()
        choose=policy[None,:,ix] if first is None or t else np.full((1,len(cfg),n),first)
        bmass=mass*choose
        use=bmass.sum(2)
        actions.append(use)
        risk.append(a[None,:]*(1-use)+q*use)
        if t==H-1:break
        next_mass=np.zeros((2,len(cfg),n+t+2))
        recorded=bmass*r[None,:,None]
        next_mass[:,:,:n]=mass-recorded
        j=np.arange(n)+depth+1
        next_mass[:,:,j]+=observed[:,:,None]*recorded
        next_mass[:,:,j+1]+=(1-observed[:,:,None])*recorded
        mass=next_mass
    return np.stack(actions,2),np.stack(risk,2),np.concatenate(visits,2)
def primary(policy,idx,tag,s):
    cfg=np.array([[.27,1.,1.]])
    history=[];stats={}
    save={}
    for mode,first,sham in [('free',None,False),('first_A',0,False),('first_B',1,False),('sham',None,True)]:
        act,loss,mass=propagate(policy,cfg,8,idx,first,sham)
        error=loss.mean(0)[0];pb=act.mean(0)[0]
        stats[mode]=error.sum()
        save[mode]=mass[:,0]
        for j in range(8):
            history.append(dict(agent=tag,seed=s,mode=mode,step=j+1,prob_B=pb[j],risk=error[j],
              cumulative=error[:j+1].sum(),vs_A=.27*(j+1)-error[:j+1].sum(),
              prob_if_good=act[0,0,j],prob_if_bad=act[1,0,j],risk_if_good=loss[0,0,j],risk_if_bad=loss[1,0,j]))
    stats.update(p_initial=policy[0,idx[8,0,0]],p_after_win=policy[0,idx[7,1,0]],
        p_after_error=policy[0,idx[7,0,1]],extra_first=history[0]['risk']-.27,
        win_vs_A=8*.27-stats['free'],win_by_first_B=stats['first_A']-stats['first_B'],sham_penalty=stats['sham']-stats['free'])
    return history,stats,save
def legacy(s,ch,st,idx):
    # Native D-bias MLP estimates. Unknown outcomes feed one channel only.
    with np.load(OLD/f'raw/mlp_{s}.npz') as d:
        params=[d[f'w{i}'] for i in range(6)]
    data=np.zeros((len(st),4))
    data[:,2*ch:2*ch+2]=st[:,1:]
    x=np.log1p(data)/3.
    for i in (0,2):x=np.tanh(x@params[i]+params[i+1])
    p=(1/(1+np.exp(-(x@params[4]+params[5]))))[:,ch]
    val=np.zeros((len(st),2))
    for i,(h,w,f) in enumerate(st):
        val[i]=[.27,p[i]]
        if h>1:
            val[i,0]+=val[idx[h-1,w,f]].min()
            val[i,1]+=(1-p[i])*val[idx[h-1,w+1,f]].min()+p[i]*val[idx[h-1,w,f+1]].min()
    return p,val
def run():
    check()
    cfg=schedule()
    st,idx=locations(10)
    prime=np.flatnonzero((cfg==[.27,1.,1.]).all(1)).item()
    optimal=ideal(cfg,10,st,idx)
    store('grid',states=st,settings=cfg,optimal=optimal)
    grid=[];main=[];steps=[];legacy_rows=[]
    x=features(cfg,st)
    for name in ('optimal','alwaysA','alwaysB','full','short'):
        for s in SEEDS if name in ('full','short') else ('ref',):
            if name=='optimal':policy=optimal.argmin(2).astype(float)
            elif name.startswith('always'):policy=np.full((len(cfg),len(st)),float(name=='alwaysB'))
            else:policy=net(x,weights(s,name))[0].reshape(len(cfg),len(st))
            assert np.isfinite(policy).all()
            histories,point,details=primary(policy[prime:prime+1],idx,name,s)
            steps.extend(histories)
            main.append(dict(agent=name,seed=s,**point))
            mass_fields={}
            for H in range(1,11):
                act,loss,m=propagate(policy,cfg,H,idx)
                total=loss.sum(2).mean(0)
                lower=optimal[:,idx[H,0,0]].min(1)
                assert np.all(total>=lower-1.e-12)
                if name=='optimal':np.testing.assert_allclose(total,lower,atol=1.e-12,rtol=0)
                if name in ('full','short'):
                    mass_fields[f'h{H}']=m
                for j,(a,r,c) in enumerate(cfg):
                    grid.append(dict(agent=name,seed=s,H=H,a=a,r=r,stable=int(c),first_B=policy[j,idx[H,0,0]],
                         total=total[j],optimal=lower[j],regret=total[j]-lower[j],uses=act[:,j].sum(1).mean(),
                         if_good=loss[0,j].sum(),if_bad=loss[1,j].sum()))
            if name in ('full','short'):
                store(f'policy_{name}_{s}',policy=policy,**details)
                for i,group in enumerate(((1,2,3,4,5,6),(7,8),(9,),(10,))):
                    store(f'occupancy_{name}_{s}_{i}',**{f'h{h}':mass_fields[f'h{h}'] for h in group})
            print(name,s,point['free'],flush=True)
    for s in SEEDS:
        for j in range(2):
            p,values=legacy(s,j,st,idx)
            pol=values.argmin(1)[None,:].astype(float)
            store(f'legacy_{s}_{j}',p=p,q=values)
            for h in range(1,9):
                a,loss,m=propagate(pol,cfg[prime:prime+1],h,idx)
                root=idx[h,0,0]
                legacy_rows.append(dict(seed=s,channel='BC'[j],H=h,estimated_initial_B_risk=p[root],
                    Q_A=values[root,0],Q_B=values[root,1],first_B=int(pol[0,root]),
                    total=loss.sum(2).mean(),uses=a.sum(2).mean()))
    write('legacy',legacy_rows);write('steps',steps);write('primary',main)
    for key in main:
        name,s=key['agent'],key['seed']
        write(f'grid_{name}_{s}',[v for v in grid if v['agent']==name and v['seed']==s])
if __name__=='__main__':run()
