"""Exploratory analysis after the run. Fixed equal mixture of the three known generators.
The conditional terminal risks are estimates from training worlds, not exact constants.
No controller weights or own-policy decisions are changed.
"""
from functools import lru_cache
import numpy as np
from world import load
from analyze import write
from collections import defaultdict

def run():
    labels=np.concatenate([load(f'train_world_{j}')['kind'] for j in range(8)])
    losses=np.concatenate([np.stack([load(f'train_outcome_{j}')[k] for k in ('base','wide')],1) for j in range(8)])
    costs=np.vstack([losses[labels==k].mean(0) for k in range(3)])
    # N and T have identical conditional risk in the generator. Pool for more precision.
    costs[1:]=losses[labels!=0].mean(0)
    write('reference_costs',[dict(world=k,base=a,wide=b) for k,(a,b) in zip('HNT',costs)])
    theta=np.array([[1.,7/8],[.5,.5],[1.,.5]])
    @lru_cache(None)
    def solve(state,allow):
        r,b,l,e=state
        like=theta[:,0]**r*(1-theta[:,0])**b*theta[:,1]**l*(1-theta[:,1])**e
        post=like/like.sum()
        probs=post@theta
        values=list(post@costs+[0,.08])
        if sum(state)<16:
            for j,fee in enumerate((.002,.003)):
                if not allow and j==0:
                    values.append(np.inf)
                    continue
                for bit,p in enumerate((probs[j],1-probs[j])):
                    child=list(state)
                    child[2*j+bit]+=1
                    fee+=p*solve(tuple(child),allow)[0]
                values.append(fee)
        return min(values),int(np.argmin(values)),values
    dist=[]
    for allow in (True,False):
        root=solve((0,0,0,0),allow)
        for k,world in enumerate('HNT'):
            currents={((0,0,0,0),False):1.}
            final=np.zeros(6)
            for _ in range(17):
                pending=defaultdict(float)
                for (st,paid),mass in currents.items():
                    val,action,_=solve(st,allow)
                    if action<=1:
                        final+=mass*np.array([1.,action,paid,sum(st[:2]),sum(st[2:]),costs[k,action]+.08*action+.002*sum(st[:2])+.003*sum(st[2:])])
                    else:
                        j=action-2
                        for bit,p in enumerate((theta[k,j],1-theta[k,j])):
                            if p>0:
                                child=list(st);child[2*j+bit]+=1
                                pending[tuple(child),paid or j==0]+=p*mass
                currents=pending
            assert np.isclose(final[0],1)
            dist.append(dict(allow_R=allow,world=world,expand=final[1],ever_R=final[2],mean_R=final[3],mean_L=final[4],
                             estimated_cost=final[5],root_R=root[2][2] if allow else '',root_L=root[2][3],root_value=root[0]))
        assert np.isclose(root[0],np.mean([z['estimated_cost'] for z in dist[-3:]]))
    write('reference_plan',dist)
if __name__=='__main__':run()
