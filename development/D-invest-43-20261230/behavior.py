"""Descriptive tests of transition rules on each policy's own histories."""
from trials import *
check()
table=[];detail=[]
for m,a in itertools.product(MODES,ARMS):
    part={s:[] for s in SEEDS}
    for b in BLOCKS:
        d=read(f'{m}{a}{b}')
        p=read(f'base{b}')['p'][:,None,:]
        for s in SEEDS:
            log=d[f'code{s}'][:,:13]
            f=log%2==p
            part[s].append(np.stack([f,log>=8]))
    for s in SEEDS:
        f,err=np.concatenate(part[s],axis=3)
        switch=f[:-1]!=f[1:]
        def avg(x,mask):return x[mask].mean() if mask.any() else ''
        for i,n in enumerate(NAMES):
            pref=dict(mode=m,arm=a,seed=s,case=n)
            u=switch[:,i];loss=err[:-1,i]
            table.append(dict(**pref,first_follow=f[0,i].mean(),switches=u.sum(),
                              both_directions=((f[1:,i]&~f[:-1,i]).any(0)&(~f[1:,i]&f[:-1,i]).any(0)).mean(),
                              agreement=(u==loss).mean(),after_loss=avg(u,loss),after_success=avg(u,~loss)))
            for t in range(11):
                detail.append(dict(**pref,decision=t+1,loss=loss[t].sum(),after_loss=avg(u[t],loss[t]),
                                   after_success=avg(u[t],~loss[t]),agreement=(u[t]==loss[t]).mean()))
write('behavior',table)
write('by_step',detail)
# Exhaustive continuation test for Rel. Each comparison uses the preceding
# action the network actually took. Cases are unweighted.
d=read('tree');w=d['reward'];out=[]
for m,s in itertools.product(MODES,SEEDS):
    actions=d[m+str(s)].argmax(2)
    flip=np.diff(actions,axis=1)!=0
    miss=flip!=(w==0)
    for t in range(11):
        out.append(dict(mode=m,seed=s,decision=t+1,first_action=actions[0,0],
                        discrepancies=miss[:,t].sum(),distinct_prefixes=2**(t+1),
                        disagreeing_prefixes=miss[::2**(10-t),t].sum(),
                        episode_any_disagreement=miss.any(1).sum()))
write('tree_behavior',out)
