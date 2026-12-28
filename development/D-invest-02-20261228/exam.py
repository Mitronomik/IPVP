"""Frozen examination at a held-out known method risk. No training or draws."""
from world import *
from learn import net,SEEDS
import csv,json
a=.27
fees=np.arange(41)/500
s,j=IDX.T
N=len(IDX)
keys=[(6,(0,2,7)),(0,(0,2,7)),(6,(3,3,3)),(0,(3,3,3))]
target=[int(np.flatnonzero((s==n)&(F[j]==r).all(1)).item()) for n,r in keys]
def table(file,rows):
    with open('results/'+file+'.csv','x') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def belief(useS=True,useF=True):
    return rates(PS[s] if useS else np.full((N,2),.5),PR[j] if useF else np.full((N,2),.5))
c,b=belief()
opt,G=backward(a,0,c,b)
def oracle(useS,useF):
    v,g=backward(a,0,*belief(useS,useF))
    return (g>0).astype(float),(g[:,0,None]>fees).astype(float)
def network(name):
    with np.load('raw/'+name+'.npz') as raw:
        par=[raw[f'final_{i}'] for i in range(6)]
    x=state_features(IDX,a,0)
    p=net(x.reshape(-1,9),par)[0].reshape(N,-1)
    first=np.broadcast_to(x[:,0,None,:],(N,len(fees),9)).copy()
    first[:,:,1]=fees/.05
    return p,net(first.reshape(-1,9),par)[0].reshape(N,-1)
def latent(p):
    # Mean cost in each hidden world given the displayed archive. Level 0/1 = short/long, fresh/persistent.
    ans=np.empty((2,2,N,2))
    for k,ct in enumerate(C):
        uc=np.full((N,H),ct)
        uc[:,-1]=0
        parts=[]
        for q in Q:
            v,g=backward(a,0,uc,np.full_like(p,q),p)
            A=v[:,0]+p[:,0]*g[:,0]
            parts.append(np.stack([A,A-g[:,0]],1))
        ans[k,0]=parts[0]
        ans[k,1]=(parts[1]+parts[2])/2
    return ans
def expected_hidden(p,cost):
    y=cost[:,:,:,0]*(1-p[:,0])+cost[:,:,:,1]*p[:,0]
    out={}
    for mask,ct,qt in [('free',LC[s],LQ[j]),('shuffle_duration',PC[s,None]*np.ones((1,2)),LQ[j]),
                         ('shuffle_series',LC[s],PQ[j,None]*np.ones((1,2))),
                         ('shuffle_both',PC[s,None]*np.ones((1,2)),PQ[j,None]*np.ones((1,2)))]:
        prob=ct.T[:,None,:]*qt.T[None,:,:]
        np.testing.assert_allclose(prob.sum(2),1,atol=5e-14,rtol=0)
        out[mask]=(y*prob).sum(2)
    return out
def report():
    summary=[]; worlds=[];focus=[];curves=[];criteria={}
    maskrows=[];cases={}
    for nm in ('oracle','only_duration','only_series','no_archive','alwaysA','alwaysB',*[m+str(seed) for seed in SEEDS for m in ['full','short']]):
        neural=nm.startswith(('full','short'))
        if neural:p,p0=network(nm)
        elif nm.startswith('always'):
            p=np.full_like(b,float(nm=='alwaysB'))
            p0=np.full((N,len(fees)),p[0,0])
        else:p,p0=oracle(nm in ('oracle','only_duration'),nm in ('oracle','only_series'))
        np.testing.assert_allclose(p[:,0],p0[:,0],atol=2e-14,rtol=0)
        o=visit(c,b,p)
        v,g=backward(a,0,c,b,p)
        va=v[:,0]+p[:,0]*g[:,0]
        vb=va-g[:,0]
        costs=latent(p)
        hidden=expected_hidden(p,costs)
        total=va[:,None]-p0*(g[:,0,None]-fees)
        np.testing.assert_allclose(total[:,0],(o*(a+p*(b-a))).sum(1),rtol=0,atol=2e-14)
        np.testing.assert_allclose(total[:,0]@MASS,hidden['free'].mean(),rtol=0,atol=2e-14)
        obs=np.trapezoid(p0,fees,axis=1)
        fair=G[:,0].clip(0,fees[-1])
        extra=np.diff(p0,axis=1).max(1)
        if neural:
            save('raw/choices_'+nm+'.npz',policy=p,price_response=p0,conditional_forced=costs,fees=fees)
            save('raw/visits_'+nm+'.npz',occupancy=o)
        else:
            save('raw/ref_'+nm+'.npz',policy=p.astype('uint8'),price_response=p0.astype('uint8'),
                 conditional_forced=costs,fees=fees,occupancy=o)
        for tag,z in hidden.items():
            for ci,ct in enumerate(C):
                for qi,kind in enumerate(('fresh','persistent')):
                    worlds.append(dict(agent=nm,display=tag,c=ct,quality=kind,loss=z[ci,qi]))
        for i in range(N):
            row=dict(agent=nm,id=i,continued=s[i],f1=F[j[i],0],f2=F[j[i],1],f3=F[j[i],2],mass=MASS[i],
                pr_long=PS[s[i],1],pr_persistent=PR[j[i],1],first_B=p[i,0],loss=v[i,0],
                first_A_loss=va[i],first_B_loss=vb[i],advantage=g[i,0],optimal_advantage=G[i,0],
                area=obs[i],optimal_clipped=fair[i],max_increase=extra[i])
            maskrows.append(row)
            if i in target:focus.append(dict(**row,at_08=p0[i,-1]))
        for fi,fee in enumerate(fees):
            r=dict(agent=nm,fee=fee,first_B=MASS@p0[:,fi],expected_cost=MASS@total[:,fi])
            for i in target:
                r['p_'+str(i)]=p0[i,fi]
                r['cost_'+str(i)]=total[i,fi]
            curves.append(r)
        u=dict(agent=nm,first_B=MASS@p[:,0],**{key:z.mean() for key,z in hidden.items()},
              above_optimum=MASS@(v[:,0]-opt[:,0]),area_MAE=MASS@abs(obs-fair),
              increasing_rows=int((extra>1e-12).sum()),increasing_mass=MASS@(extra>1e-12),
              max_increase=max(0.,extra.max()))
        summary.append(u)
        cases[nm]=dict(summary=u,p=p0[target,0],high=p0[target,-1],gain=g[target,0])
    for seed in SEEDS:
        f=cases['full'+str(seed)]
        p=f['p']; gain=f['gain'];r=f['summary'];short=cases['short'+str(seed)]
        flags=dict(
            probe=p[0]>=.8,short_history=p[1]<=.2,fresh_history=p[2]<=.2,
            immediate=short['p'][0]<=.2,expensive=f['high'][0]<=.2,
            gain=gain[0]>0,no_gain_short=gain[1]<0,no_gain_fresh=gain[2]<0,
            beats_A=r['free']<cases['alwaysA']['summary']['free'],
            beats_immediate=r['free']<short['summary']['free'],
            beats_blind=r['free']<cases['no_archive']['summary']['free'],
            duration_matters=r['free']<r['shuffle_duration'],series_matter=r['free']<r['shuffle_series'])
        criteria[str(seed)]={k:bool(v) for k,v in flags.items()}|{'all':all(flags.values())}
    for key,rows in [('summary',summary),('hidden_worlds',worlds),('focus',focus),('price',curves)]:
        table(key,rows)
    for nm in cases:table('profile_'+nm,[r for r in maskrows if r['agent']==nm])
    with open('results/decision.json','x') as out:json.dump(criteria,out,indent=2)
    print('archives',N,'states',len(Z),'fees',len(fees),'focus',target,'rows',len(maskrows))
    print(criteria)
if __name__=='__main__':report()
