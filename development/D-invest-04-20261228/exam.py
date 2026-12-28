"""Fixed exam including payoff of the decision on the previous controller."""
import csv,json
from data import *
from learn import prepare,forward
def write(name,rows):
    with open('results/'+name+'.csv','x') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def infer(m,method,seed):
    if method in ('varied','same','shuffle'):
        weights=load(('varied' if method=='shuffle' else method)+str(seed))
        u,h,_=forward(prepare(m),[weights['param'+str(i)] for i in range(4)])
        return u,h
    n=m[...,0]
    means=m[...,1]/n
    h=n[:,1,:]/n.sum(1)
    if method=='strata':
        h[:]=n[:,1,:].sum(1)[:,None]/n.sum((1,2))[:,None]
    return (1-h)*means[:,0]+h*means[:,1],h
def update(G,env):
    # The same critic update as D-invest-03, using a fixed estimate.
    z=np.zeros((len(G),17))
    for k in range(16):
        p=1/(1+np.exp(-env['base']-z[:,k,None]))
        v=p*(1-p)
        g=(v*(env['train']-G[:,None])).mean(1)/np.maximum(.005,v.mean(1))
        z[:,k+1]=np.clip(z[:,k]-400/(k+2)*g,-45,45)
    return z,1/(1+np.exp(-env['y']-z[:,-1,None]))
def evaluate(seed,summaries,flags):
    env=prior(seed)
    z=draw(seed,False)
    relabel=permute(z,seed)
    jobs=z['jobs']
    m=moments(z)[:,0]
    m2=moments(z,relabel)[:,0]
    save(f'exam{seed}',**z,relabel=relabel,moments=m,relabeled_moments=m2)
    raw,old=infer(m,'pool',seed)
    np.testing.assert_allclose(raw,infer(m2,'pool',seed)[0],rtol=0,atol=2e-14)
    origin=raw[:,0]-raw[:,1]
    # No oracle parameters enter either model's update.
    decisions={}
    for method in ('pool','same','varied','strata','shuffle'):
        pred,w=infer(m if method!='shuffle' else m2,method,seed)
        gh=pred[:,0]-pred[:,1]
        path,p=update(gh,env)
        decisions[method]=(pred,w,gh,path,p)
    world=jobs[:,0].astype(int)
    q,k,d=jobs[:,1:4].T
    exact=(env['law']*np.arange(9)).sum((2,3,4))[world]
    gain=exact[:,0]-exact[:,1]
    A=exact[:,0]+d*(2*q-1)
    diff=env['test']-gain[:,None]
    best=A[:,None]+np.minimum(0,diff)
    scopes={'biased':k*d!=0,'under':k*d>0,'over':k*d<0,'clean':k*d==0,
            'no_link':(k==0)&(d!=0),'no_shift':(k!=0)&(d==0),'neither':(k==0)&(d==0)}
    for w in range(3):scopes['biased_world'+str(w)]=(world==w)&scopes['biased']
    stats={};rows=[]
    for method,(pred,w,gh,path,p) in decisions.items():
        cost=A[:,None]+p*diff
        regret=(cost-best).mean(1)
        error=abs(gh-gain)
        shift=gh-origin
        moved=abs(shift)>.04
        direction=(shift*(gain-origin)>0)&moved
        save(f'{method}{seed}_profiles',fee=env['test'],estimate=pred,weights=w,path=path,p=p,cost=cost,best=best)
        for tag,i in scopes.items():
            r=dict(seed=seed,group=tag,method=method,n=int(i.sum()),true_G=gain[i].mean(),
                 estimate=gh[i].mean(),mae=error[i].mean(),regret=regret[i].mean(),
                 moved=moved[i].mean(),directed=direction[i].mean(),bias=shift[i].mean(),
                 moved_weight=abs(w[i]-old[i]).mean(),closer=int((error[i]<abs(origin[i]-gain[i])).sum()),
                 worse=int((error[i]>abs(origin[i]-gain[i])).sum()),wrong_sign=int((gh[i]*gain[i]<0).sum()))
            summaries.append(r)
            stats[tag,method]=r
        for t,(a,b,c,h,f) in enumerate(jobs):
            rows.append(dict(seed=seed,id=t,world=int(a),q=b,k=c,delta=h,rep=int(f),method=method,
                   weightA=w[t,0],weightB=w[t,1],lossA=pred[t,0],lossB=pred[t,1],estimate=gh[t],
                   truth=gain[t],error=error[t],change=shift[t],regret=regret[t],z=path[t,-1]))
    write('tasks'+str(seed),rows)
    a=stats['biased','varied']
    b=stats['clean','varied']
    ref=stats['clean','pool']
    checks=dict(under=stats['under','varied']['directed']>=.90,over=stats['over','varied']['directed']>=.90,
         clean_rate=b['moved']<=.05,mae_vs_pool=a['mae']<.25*stats['biased','pool']['mae'],
         mae_vs_same=a['mae']<stats['biased','same']['mae'],mae_vs_shuffle=a['mae']<stats['biased','shuffle']['mae'],
         cost_vs_pool=a['regret']<stats['biased','pool']['regret'],cost_vs_same=a['regret']<stats['biased','same']['regret'],
         preserve_mae=b['mae']<=ref['mae']+.01,preserve_cost=b['regret']<=ref['regret']+.001)
    flags[str(seed)]={k:bool(v) for k,v in checks.items()}|{'all':all(checks.values())}
    print(seed,len(rows),flags[str(seed)],flush=True)
if __name__=='__main__':
    validate()
    summaries=[];flags={}
    for seed in seeds:evaluate(seed,summaries,flags)
    write('summary',summaries)
    flags['all']=all(u['all'] for u in flags.values())
    with open('results/decision.json','x') as f:json.dump(flags,f,indent=2)
