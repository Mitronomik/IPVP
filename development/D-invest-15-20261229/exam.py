from common import *
from native import plans,continuation
def baselines(k):
    periodic=np.broadcast_to(np.arange(H)%8==7,k.shape)
    follow=periodic.copy();lr=periodic.copy()
    evidence=np.zeros(len(k))
    for j in range(H):
        if j:follow[:,j]|=follow[:,j-1]&(k[:,j-1]>=6)
        lr[:,j]|=evidence>0
        z=k[:,j]*np.log(1.4)+(8-k[:,j])*np.log(.6)
        evidence=np.maximum(0,evidence+np.where(lr[:,j],z,0))
    return dict(stop=np.zeros_like(periodic),always=np.ones_like(periodic),clock=periodic,
                follow=follow,likelihood=lr)
def run():
    g=gen(0,1);state=g.random(8192)<.5
    k=g.binomial(8,np.where(state,.7,.5)[:,None],(8192,16)).astype('i1')
    save('pool',state=state,k=k)
    u=gen(0,4).random((2048,H,8))
    potential=np.stack([trials(u,t) for t in TAU])
    for i,chunk in enumerate(np.split(u,8)):save(f'u{i}',u=chunk)
    save('outcomes',tau=TAU,k=potential)
    policies={}
    for s in A:
        a=plans(k,s)
        ix=gen(s,2).choice(np.flatnonzero((a['t']>=1)&(a['t']<=40)),(2048,H))
        t=a['t'][ix];n=a['n'][ix]
        x=np.stack((t/40.,n/16.,a['start'][ix,n],a['pause'][ix,t-1]),axis=2)
        assert np.isfinite(x).all()
        save(f'plans{s}',index=ix,**a)
        for group in ('N','D13'):
            tag=f'A{s}_{group}'
            p=np.load(f'prior/net{s}_{group}.npz')
            w=[p['step384_p'+str(i)] for i in range(4)]
            old=(p['act'][:,384:]==2).all(1)
            frozen,_=continuation(w,x,potential[0],False)
            policies[tag+'_frozen']=np.tile((frozen<2)[None],(4,1,1))
            actions=[]
            for j,y in enumerate(potential):
                act,z=continuation(w,x,y,True)
                actions.append(act)
                # unchanged clones equal the inherited step384. Persist all changed rows.
                changed=np.flatnonzero((act<2).any(1))
                save(f'{tag}_{j}',index=changed,**{f'param{i}':b[changed] for i,b in enumerate(z)})
            save(tag,old=old,act=actions,frozen=frozen)
            policies[tag]=np.array(actions)<2
            print(tag,'done',flush=True)
    for s in B:
        logits=read('final'+str(s))['logits'][None]
        for mode,channel,allow in [('open',0,True),('sealed',1,False),('deprived',0,False)]:
            policies[f'B{s}_{mode}']=np.array([rollout(logits,y,channel,allow)[0] for y in potential])
        for mode in ('sealed','deprived'):
            a=policies[f'B{s}_{mode}']
            assert (a==a[0,0]).all()
    for j,y in enumerate(potential):
        for label,buy in baselines(y).items():
            if label not in policies:policies[label]=np.empty_like(potential,bool)
            policies[label][j]=buy
    for name,buy in policies.items():
        assert buy.shape==potential.shape
        save('trace_'+name,buy=np.packbits(buy,axis=2),reward20=units(buy,potential))
if __name__=='__main__':run()
