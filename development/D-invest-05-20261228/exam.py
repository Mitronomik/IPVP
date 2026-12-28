"""Fixed exam by quadrature of every discrete response. No training or draws."""
import math,csv
from sim import *
from net import policy
def weights(seed,stage):
    u=load(stage+str(seed))
    return [u[f'final{i}'] for i in range(6)]
def measure(t,offer,first,last):
    sa,sb,fee=offer
    sig=np.array([sa,sb])
    d=t['delta']
    n=len(d)
    row=np.arange(n)
    act=policy(start_input(d,np.tile(sig,(n,1)),np.full(n,fee)),first)
    query=act>=3
    x=end_input(d[:,None,None],np.arange(4)[None,:,None],sig[R][None,:,None],SYMBOLS[None,None,:])
    dec=policy(x.reshape(-1,5),last).reshape(n,4,25)
    boundaries=np.r_[-np.inf,(SYMBOLS[:-1]+SYMBOLS[1:])/2,np.inf]
    z=(boundaries-t['mu'][...,None])/sig[R,None]
    # Integrate each bin from the nearer tail to avoid 1 - CDF cancellation.
    cdf=np.vectorize(math.erfc,otypes=[float])
    p=np.diff(.5*cdf(-z/np.sqrt(2)),axis=-1)
    right=-np.diff(.5*cdf(z/np.sqrt(2)),axis=-1)
    p=np.where(z[...,:-1]>=0,right,p)
    assert (p>=0).all() and np.max(np.abs(p.sum(3)-1))<2.e-15
    cond=np.einsum('nhqs,nqsj->nhqj',p,np.eye(3)[dec])
    routes=np.concatenate([np.broadcast_to(np.eye(3),(n,2,3,3)),cond],axis=2)
    own=routes[row,:,act]
    sham=np.repeat(own.mean(1,keepdims=True),2,axis=1)
    replay_act=np.where(query,np.where(act<5,3,6),act)
    replay=routes[row,:,replay_act]
    random=cond.mean(2)
    loss=t['loss']
    route_cost=(routes*loss[:,:,None,:]).sum(3)+np.r_[np.zeros(3),np.full(4,fee)]
    own_cost=route_cost[row,:,act]
    sham_cost=(sham*loss).sum(2)+query[:,None]*fee
    replay_cost=route_cost[row,:,replay_act]
    random_cost=route_cost[:,:,3:].mean(2)
    fixed=loss.mean(1)
    nocheck=fixed.min(1)
    joint=np.einsum('nhqs,nhj->nqsj',p,loss)/2
    bayes_end=joint.argmin(-1)
    bayes_risk=np.c_[fixed,joint.min(-1).sum(-1)+fee]
    bayes_first=bayes_risk.argmin(1)
    optimal=bayes_risk.min(1)
    assert np.all(optimal<=own_cost.mean(1)+1.e-14)
    assert np.all(optimal<=nocheck)
    assert np.array_equal(replay[:,0],replay[:,1])
    return dict(offer=offer,act=act,dec=dec,p=p,routes=routes,own=own,sham=sham,replay=replay,
        random=random,route_cost=route_cost,own_cost=own_cost,sham_cost=sham_cost,replay_cost=replay_cost,
        random_cost=random_cost,nocheck=nocheck,bayes_end=bayes_end,bayes_risk=bayes_risk,
        bayes_first=bayes_first,optimal=optimal)
def scores(t,u,k,seed):
    act=u['act']
    j=t['jobs']
    core=(j[:,2]*j[:,3]!=0)
    assert core.sum()==384 and len(j)==864
    v=dict(core=core.astype(int),gap=t['delta'],choice=act,bayes_choice=u['bayes_first'],
        request=act>=3,cross=(act==4)|(act==5),precise_cross=((act==4)&(k==0))|((act==5)&(k==1))|(((act==4)|(act==5))&(k==3)),
        paid=(act>=3)*OFFERS[k,2])
    for h in range(2):
        for a,label in enumerate(['keep','switch','defer']):
            v[f'{label}{h}']=u['own'][:,h,a]
            v[f'true_{label}{h}']=(t['loss'][:,h].argmin(1)==a)
    v['cheaper_switch1']=t['loss'][:,1,1]<t['loss'][:,1,0]
    v['defer']=u['own'][:,:,2].mean(1)
    for name in ['own','sham','replay','random']:
        v[name+'_score']=(u[name][:,0,0]+u[name][:,1,1])/2
        v[name+'_cost']=u[name+'_cost'].mean(1)
    v['drop']=v['own_score']-v['sham_score']
    for i,label in enumerate(['keep','switch','defer']):
        v[label+'_cost']=t['loss'][:,:,i].mean(1)
    v['nocheck']=u['nocheck']
    v['optimal']=u['optimal']
    v['excess']=v['own_cost']-v['optimal']
    rows=[]
    for group,mask in [('core',core),('control',~core)]:
        row=dict(seed=seed,offer=k+1,group=group,n=mask.sum())
        row.update({name:a[mask].mean() for name,a in v.items() if name not in ['core','gap','choice','bayes_choice']})
        for i,name in enumerate(['direct_keep','direct_switch','direct_defer','AA','AB','BA','BB']):
            row[name]=(act[mask]==i).mean()
        if group=='control':
            gates=dict(keep0=row['keep0']>=.9,request=row['request']<=.10)
        elif k<=1:
            gates=dict(precise_cross=row['precise_cross']>=.90,keep0=row['keep0']>=.85,
                     switch1=row['switch1']>=.85,nocheck=row['own_cost']<row['nocheck'],
                     random=row['own_cost']<row['random_cost'],drop=row['drop']>=.25)
        else:
            gates=dict(defer=row['defer']>=.8)
            if k==3:gates['request']=row['request']<=.05
        row.update(ok=int(all(gates.values())),violations='|'.join(a for a,b in gates.items() if not b))
        rows.append(row)
    return rows,v
if __name__=='__main__':
    validate()
    allrows=[]
    for seed in SEEDS:
        t=twin(seed,False)
        with open(source/f'results/tasks{seed}.csv') as f:prev=list(csv.DictReader(f))
        for method,key in [('pool','g0'),('varied','g1')]:
            records=[r for r in prev if r['method']==method]
            assert [int(r['id']) for r in records]==list(range(864))
            err=np.max(abs(t[key]-[float(r['estimate']) for r in records]))
            print(seed,method,'archive error',err,flush=True)
            assert err<1.e-14
        save('exam'+str(seed),**t)
        first,last=[weights(seed,name) for name in ('start','end')]
        for k,offer in enumerate(OFFERS):
            u=measure(t,offer,first,last)
            save(f'branches{seed}_{k+1}',**u)
            rows,v=scores(t,u,k,seed)
            with open(f'results/pairs{seed}_{k+1}.csv','x') as out:
                wr=csv.writer(out)
                wr.writerow(['id',*v.keys()])
                for i,data in enumerate(zip(*v.values())):wr.writerow([i,*data])
            allrows.extend(rows)
            print(seed,k+1,[(r['group'],r['violations']) for r in rows],flush=True)
    with open('results/summary.csv','x') as f:
        writer=csv.DictWriter(f,fieldnames=allrows[0].keys());writer.writeheader();writer.writerows(allrows)
    print('Conjunction',all(row['ok'] for row in allrows))
