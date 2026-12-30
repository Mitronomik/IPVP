"""Closed-loop choice. Same truth and same potential per-method noise across alternatives."""
from exam import *
def run():
    g=gen(0,5)
    h=g.integers(0,2,(N,24),dtype=np.int8)
    noise=g.random((N,24,2))
    save('future',h=h,noise=noise)
    d=read('world1');history=d['records']
    table=[];summary=[];curves=[]
    for s in SEEDS:
        dec,plan,_=loadnet(s)
        a0=out(history,plan).argmin(1)
        for switch in (0,1):
            role=d['role']^switch
            q=d['q'][:,::(-1 if switch else 1)]
            for method in ('own','absolute','hold'):
                x=history.copy();rec={};events=[]
                for t in range(24):
                    if method=='own':
                        score=out(x,plan);a=score.argmin(1)
                    elif method=='hold':a=a0
                    else:
                        n,_,c=counts(x)
                        a=rule(n,c,True)
                    if method!='absolute' and t==0:assert np.array_equal(a,a0)
                    truth=h[I//4,t]
                    y=truth^(noise[I//4,t,a]>=q[I,a])
                    z=out(x,dec)[I,2*a+y]
                    record=dict(action=a.astype('i1'),y=y.astype('i1'),logit=z)
                    if method=='own':record.update(scoreA=score[:,0],scoreB=score[:,1])
                    for j,v in record.items():rec.setdefault(j,[]).append(v)
                    events.append(dict(select=a==role,accuracy=(z>=0)==truth,logloss=bce(z,truth),
                                       positive=y,pick_B=a,move=(a!=rec['action'][t-1]) if t else np.zeros(M,bool)))
                    x=np.column_stack((x[:,1:],code(a,y,truth)))
                save(f'live{s}_{switch}_{method}',**{k:np.stack(v,1) for k,v in rec.items()})
                label=dict(seed=s,switch=switch,method=method)
                for t,r in enumerate(events):
                    table.append(dict(**label,step=t+1,**{k:v.mean() for k,v in r.items()}))
                for lo,hi in [(0,6),(6,12),(12,18),(18,24),(0,24)]:
                    line=dict(**label,first=lo+1,last=hi)
                    for key in events[0]:
                        v=np.stack([r[key] for r in events[lo:hi]],1).reshape(N,-1).mean(1)
                        line[key]=v.mean()
                        line[key+'_se']=v.std(ddof=1)/np.sqrt(N)
                    summary.append(line)
                curves.append((s,switch,method,np.stack([r['select'] for r in events],1)))
                print(s,switch,method,'completed')
    write('timeline',table);write('blocks',summary)
    diffs=[]
    for s in SEEDS:
        for b in (0,1):
            use={m:x[:,18:].reshape(N,-1).mean(1) for ss,bb,m,x in curves if ss==s and bb==b}
            for m in ['hold','absolute']:
                v=use['own']-use[m]
                diffs.append(dict(seed=s,switch=b,own_minus=m,late_difference=v.mean(),se=v.std(ddof=1)/np.sqrt(N)))
    write('late_pairs',diffs)
if __name__=='__main__':run()
