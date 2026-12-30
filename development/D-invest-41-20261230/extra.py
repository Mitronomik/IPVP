"""Descriptive only, after reading the primary outcome."""
from trials import *
stats=[];profiles=[]
for a in ARMS:
    all_obs={s:[] for s in SEEDS}
    for b in BLOCKS:
        z=read('base%d'%b);d=read(f'paths{a}{b}')
        for s in SEEDS:
            log=d['code%d'%s][:,:9]
            follow=log%2==z['p'][:,None,:]
            live=np.stack([environment(z,reliability(n))[0] for n in SCEN],1)
            all_obs[s].append(np.stack([follow,log>=8,log%2==live],0))
    for s in SEEDS:
        follow,loss,addr=np.concatenate(all_obs[s],axis=3)
        for i,n in enumerate(SCEN):
            f,l,x=follow[:,i],loss[:,i],addr[:,i]
            change=f[1:]!=f[:-1]
            def rate(mask):
                return change[mask].mean() if mask.any() else ''
            stats.append(dict(arm=a,seed=s,scenario=n,address_end=x[8:].mean(),follow_end=f[8:].mean(),
                              switches=change.sum(),never_invert=f.all(0).mean(),
                              returned_episodes=(f[1:]&~f[:-1]).any(0).sum(),
                              last_rule_agreement=(change==l[:-1]).mean(),after_loss=rate(l[:-1]),after_win=rate(~l[:-1])))
            for t in range(12):
                profiles.append(dict(arm=a,seed=s,scenario=n,step=t,address=x[t].mean(),follow=f[t].mean(),error=l[t].mean()))
write('strategy',stats)
write('trajectories',profiles)
