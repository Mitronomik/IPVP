"""A. Interventions on time, hazard, price and evidence."""
from model import *
D=np.arange(65)
def forecast(k,d,h,c,w):
    return fwd(design(k,d,h,c),w)[2][:,0]
def grid(k,h,c,w):
    return np.stack([forecast(k,d,h,c,w) for d in D],1)
def rate(a):
    return a.mean() if len(a) else np.nan
def stats(t):
    z=t[t>0]
    return dict(stop=len(z),immediate=rate(t==0),return_rate=rate(z<65),
                median_capped=np.median(z) if len(z) else np.nan,
                mean_capped=rate(z),never=int((t==65).sum()))
def run():
    u=gen(0,1).random((512,16,8))
    k=np.stack([(u<q).sum(2) for q in (.5,.7)]).astype('i1')
    artificial=np.array([[a]*8+[4]*8 for a in (3,5)],'i1')
    save('A',u=u,k=k,synthetic=artificial)
    profiles=[];curves=[];pairs=[];early=[];deletion=[]
    for s in SEEDS:
        w=weights(s)
        synth=np.array([[grid(artificial,h,c,w) for c in C] for h in H])
        for r,history in enumerate(k):
            T=np.empty((4,4,len(history)),dtype='i1')
            b=belief(history)
            for i,h in enumerate(H):
                v=np.stack([grid(history,h,c,w) for c in C])
                bayes=ref(b[:,None],D,h,0)
                timer=ref(0.,D,h,0)
                for j,c in enumerate(C):
                    t=T[i,j]=first(v[j])
                    tb=first(bayes-c);tt=first(timer[None,:]-c)[0]
                    frozen=np.where(v[j,:,0]>0,0,65)
                    keys=dict(seed=s,world=r,h=h,c=c)
                    profiles.append(dict(**keys,**stats(t),bayes_stop=(tb>0).sum(),
                        bayes_return=stats(tb)['return_rate'],timer=tt,
                        mae_bayes=rate(abs(t-tb)),mae_timer_on_stop=rate(abs(t[t>0]-tt)),
                        mae_net_bayes_on_stop=rate(abs(t[t>0]-tb[t>0])),
                        frozen_return=stats(frozen)['return_rate']))
                    if r==0:
                        for d in D:
                            curves.append(dict(**keys,d=d,positive=rate(v[j,:,d]>0),
                                cumulative_among_stops=rate(t[t>0]<=d),
                                bayes_among_own_stops=rate(tb[tb>0]<=d),timer_by_d=int(tt<=d)))
                save(f'A{s}_{r}_{i}',pred=v,actions=v>0,T=T[i],bayes_base=bayes,timer_base=timer)
            if r:continue
            for var,fast,slow in [('hazard',T[3,1],T[1,1]),('cost',T[2,0],T[2,2])]:
                ix=(fast>0)&(slow>0)
                a=fast[ix];z=slow[ix]
                pairs.append(dict(seed=s,contrast=var,both=len(a),earlier=rate(a<z),tie=rate(a==z),
                        later=rate(a>z),fast_censored=(a==65).sum(),slow_censored=(z==65).sum(),
                        mean_difference_capped=rate(z-a)))
            t=T[2,1];ids=np.flatnonzero((t>0)&(t<65))
            changed=history[ids].copy();changed[:,:8]=6
            old=read(f'A{s}_0_2')['pred'][1,ids,t[ids]]
            new=forecast(changed,t[ids],.02,.1,w)
            a=synth[2,1];d=first(a)[0]
            early.append(dict(seed=s,negative0=a[0,0],positive0=a[1,0],return_day=d,
                    at_return_diff=a[1,d]-a[0,d] if 0<d<65 else np.nan,
                    n=len(ids),mean_change=rate(new-old),fraction_improved=rate(new>old)))
            save(f'early{s}',pred=synth,index=ids,day=t[ids],old=old,new=new)
        for r,history in enumerate(k):
            for i in [0,2]:
                pred=np.stack([forecast(np.where(np.arange(16)<d,-1,history),0,H[i],.1,w)
                               for d in range(17)],1)
                deletion.append(dict(seed=s,world=r,h=H[i],**stats(first(pred))))
                save(f'delete{s}_{r}_{i}',pred=pred)
    for name,data in zip(['fixed','curves','pairs','early','deletion'],[profiles,curves,pairs,early,deletion]):
        write(name,data)
if __name__=='__main__':run()
