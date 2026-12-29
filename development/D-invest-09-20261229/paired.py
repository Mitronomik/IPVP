"""Descriptive paired differences after the decision. Reuse 512 base draws as clusters."""
from neural import *
def run():
    data=[];table=[]
    for seed,_ in PAIRS:
        shifted=[read(f'b{seed}_p{i}_d{k}') for i in range(4) for k in (1,2,3)]
        stable=[read(f'b{seed}_p{i}_d0') for i in range(4)]
        def profile(group,method):
            hit=[];risk=[]
            for z in group:
                ix=(np.arange(N)[:,None],np.arange(12)[None,:],z['route_'+method])
                hit.append(z['active'][ix])
                risk.append(.20+(.025+z['edit_'+method]*np.where(z['good'][ix],-.16,.18))/4)
            h=np.array(hit);c=np.array(risk)
            return dict(early=h[:,:,5:8].any(2).mean(0),late=h[:,:,8:].mean((0,2)),
                        risk6_12=c[:,:,5:].mean((0,2)))
        for g,group in [('shift',shifted),('stable',stable)]:
            own=profile(group,'own')
            for m in ['react','react5','random','lock','mislabel']+(['sham'] if g=='shift' else []):
                ctrl=profile(group,m)
                diff={k:own[k]-ctrl[k] for k in own}
                for k,v in diff.items():
                    table.append(dict(seed=seed,group=g,own_minus=m,metric=k,mean=v.mean(),se=v.std(ddof=1)/np.sqrt(N)))
                data.append((seed,g,m,np.stack(list(diff.values()))))
    save('paired',keys=np.array([(s,g,m) for s,g,m,v in data]),metrics=np.array(list(diff)),values=np.array([v for s,g,m,v in data]))
    write('paired',table)
if __name__=='__main__':run()
