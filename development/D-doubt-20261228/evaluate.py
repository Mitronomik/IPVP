from core import *

def panel():
    g=np.random.default_rng(282603)
    a=g.random(N)<.5
    u=g.integers(13,37,N)
    roll,check,goal,noise=g.random((4,T,N))
    save('design',initial=a,u=u)
    for k,j in zip(('roll','check','goal','noise'),(roll,check,goal,noise)):save(k,x=j)
    for key in CASES:
        if key=='once':flips=np.arange(1,T+1)[:,None]==u
        else:flips=roll<dict(main=.03,stable=0,fast=.09,coin=.03)[key]
        leader=a^(flips.cumsum(0)%2==1)
        p=np.where(leader,6/7,1/7)
        save('world_'+key,leader=leader,audit=(noise<.5 if key=='coin' else check<p),y=goal<p)

def play(a,audit,w,q,plan=None,perturb=False):
    h=start(a,w)
    paid=[];ps=[];qs=[]
    first=np.ones(len(a),bool)
    for t in range(T):
        v=values(h,q)
        buy=v[:,1]<v[:,0] if plan is None else plan[t]
        obs=buy*(2.*(audit[t]^(first & perturb))-1)
        h=step(h,obs,w)
        first &= ~buy
        paid.append(buy);ps.append(head(h,w));qs.append(v)
    return np.array(paid),np.array(ps),np.array(qs)
def matched(b,g):
    m=int(b.sum())
    phase=g.permutation(N)[None,:]
    j=np.arange(T+1,dtype=np.int64)[:,None]
    period=np.diff((j*m+phase*T)//(T*N),axis=0)>0
    random=g.permutation(N*T).reshape(T,N)<m
    plans=dict(yoked=np.roll(b,1,1),period=period,random=random)
    assert all(v.sum()==m for v in plans.values())
    return plans
def run():
    panel()
    a=load('design')['initial']
    g=np.random.default_rng(282604)
    for s in SEEDS:
        for key in CASES:
            w,(myopic,q)=getparams(s,key=='coin')
            audit=load('world_'+key)['audit']
            b,p,v=play(a,audit,w,q)
            buy={'native':b}
            pred={'native':p}
            buy['short'],pred['short'],_=play(a,audit,w,myopic)
            plans=dict(never=np.zeros_like(b),always=np.ones_like(b),**matched(b,g))
            for name,plan in plans.items():
                buy[name],pred[name],_=play(a,audit,w,q,plan)
            name=f'{s}_{key}'
            save('actions_'+name,**buy)
            save('values_'+name,q=v)
            save('pred_'+name,**pred)
        for coin in (False,True):
            w,(_,q)=getparams(s,coin)
            init=np.array([True,False])
            for invert in (False,True):
                b,p,v=play(init,np.tile(init,(T,1)),w,q,perturb=invert)
                save(f'probe_{s}_{int(coin)}_{int(invert)}',buy=b,p=p,q=v)
if __name__=='__main__':run()
