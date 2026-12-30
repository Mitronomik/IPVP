"""Exploratory: score identical saved choices using an exact-law observer in float64."""
from analyze import export
from core import load,SEEDS,T,np
rows=[];delays=[]
u=load('design')['u']
init=load('design')['initial']
for s in SEEDS:
    for key,hazard in [('main',.03),('stable',0.),('fast',.09)]:
        d=load('world_'+key)
        b=load(f'actions_{s}_{key}')
        for name,query in b.items():
            state=init.astype(float)
            risk=[];sq=[]
            for t in range(T):
                state=hazard+(1-2*hazard)*state
                like=np.where(d['audit'][t],6/7,1/7)
                posterior=state*like/(state*like+(1-state)*(1-like))
                state=np.where(query[t],posterior,state)
                prob=(1+5*state)/7
                risk.append(prob*(1-prob))
                sq.append((d['y'][t]-prob)**2)
            price=.10*query.mean()
            rows.append(dict(seed=s,world=key,policy=name,brier=np.mean(sq),expected=np.mean(risk),
                            cost=np.mean(sq)+price,expected_cost=np.mean(risk)+price))
    # Compare observed delay to first payment, counting the event step as 0.
    q=load(f'actions_{s}_once')['native']
    p=load(f'pred_{s}_once')['native']
    ds=load('world_once')
    wait=np.where(q,np.arange(1,T+1)[:,None]-u,T)
    wait=np.where(wait>=0,wait,T).min(0)
    assert (wait<T).all()
    ix=(u+wait-1,np.arange(len(u)))
    delays.append(dict(seed=s,median=np.median(wait),p90=np.quantile(wait,.9),maximum=wait.max(),
                        first_paid_best=((p[ix]>=.5)==ds['leader'][ix]).mean()))
export('exact_observer',rows)
export('first_payment',delays)
