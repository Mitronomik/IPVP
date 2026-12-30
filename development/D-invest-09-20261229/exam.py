from neural import *
I=np.arange(N)[:,None]
T=np.arange(12)[None,:]
J=np.arange(4)[None,None,:]
def draw():
    g=gen(0,1);shape=(N,12,4)
    d=dict(q=g.integers(0,2,shape),h=g.binomial(48,.2,shape),a=g.binomial(64,.2,shape),shock=g.random(shape),
           b=np.stack([g.binomial(64,p,shape) for p in (.37,.03)]),fut=g.binomial(256,.2,shape),
           other=np.stack([g.binomial(256,p,shape) for p in (.37,.03)]),jitter=g.integers(0,4,(N,12)),
           random=gen(0,2).integers(0,4,(N,12)))
    save('potential',**d)
    return d
def worlds(d):
    # Enumerate disappearance before shifts so its planner controls can be reused.
    for p in range(4):
        for k in (-1,0,1,2,3):
            new=-1 if k==-1 else (p+k)%4
            name='off' if k==-1 else 'd'+str(k)
            group='off' if k==-1 else 'stable' if k==0 else 'shift'
            yield f'p{p}_{name}',group,p,J==np.where(T<5,p,new)[...,None]
    yield 'empty','empty',-1,np.zeros((1,12,4),bool)
    yield 'jitter','jitter',-1,J==d['jitter'][...,None]
    for period in (3,5):
        for r in range(period):
            yield f'period{period}_{r}',f'period{period}',-1,(T[...,None]*4+J)%period==r
def choose(w,gap,rotate=False):
    x=np.zeros((N,30))
    act=np.zeros((N,12),int);prob=np.zeros((N,12,4))
    for k in range(12):
        z=x.copy().reshape(N,6,5)
        if rotate:z[:,1:,:4]=np.roll(z[:,1:,:4],1,axis=2)
        prob[:,k]=sigmoid(fwd(z.reshape(N,30),w)[2])
        r=prob[:,k].argmax(1)
        act[:,k]=r
        x=np.column_stack((obs(r,gap[I[:,0],k,r]),x[:,:25]))
    return act,prob
def controls(d,gap,own):
    zero=own*0
    lock=own.copy();lock[:,5:]=own[:,4:5]
    strategies=dict(fixed=zero,slide=zero+(T>=5),rotate=(zero+T)%4,random=d['random'],lock=lock)
    for name,prefix in [('react',1),('react5',5)]:
        a=zero.copy() if prefix==1 else own.copy()
        for k in range(prefix,12):
            u=a[:,k-1]
            a[:,k]=(u+(gap[I[:,0],k-1,u]<=0))%4
        strategies[name]=a
    return strategies
def diag(seed,w):
    out=[]
    for i in range(4):
        for j in range(4):
            if i==j:continue
            for case,hist in [('repeat',[(i,10)]*5),('discover',[(i,10)]*5+[(i,-10)]*2)]:
                q=i if case=='repeat' else j
                for sign in (-10,10):
                    x=np.concatenate([obs(a,np.array(v)) for a,v in (hist+[(q,sign)])[-6:][::-1]])
                    y=sigmoid(fwd(x[None,:],w)[2])[0]
                    out.append(dict(seed=seed,old=i,new=j,case=case,signal=sign,target=y[q],choice=y.argmax(),
                                    **{f'pr{k}':y[k] for k in range(4)}))
    return out
def run(s,end,d):
    w=params(read(f'net{s}'));tw=params(artifact(f'net{end}_0',6))
    summary=[];cycles=[]
    for name,group,old,m in worlds(d):
        active=np.broadcast_to(m,d['a'].shape)
        good=d['shock']<np.where(active,.80,.03)
        b=np.where(good,d['b'][1],d['b'][0])
        gap=d['a']-b
        f=np.where(good,d['other'][1],d['other'][0])
        change=terminal(d['q'],d['h'],d['a'],b,tw)!=d['q']
        own,pr=choose(w,gap)
        rot,rotpr=choose(w,gap,True)
        choices=dict(own=own,**controls(d,gap,own),mislabel=rot)
        if group=='off':off=own
        if old>=0:assert np.array_equal(off[:,:6],own[:,:6])
        if group=='shift':
            choices['sham']=off
            h=active[I,T,own].copy();h[:,:5]=False
            assert np.all((off==own)|((h.cumsum(1)-h)>0))
        rec=dict(prob=pr,rotprob=rotpr,active=active,change=change,good=good)
        for key,a in choices.items():
            idx=(I,T,a)
            hit=active[idx];edit=change[idx];useful=good[idx]
            fee=.025+.010*edit
            risk=.20+(fee+edit*np.where(useful,-.17,.17))/4
            actual=((d['fut'].sum(2)+edit*(f[idx]-d['fut'][idx]))/256+fee)/4
            delta=np.diff(a,axis=1)+4
            assert ((delta>=1)&(delta<=7)).all()
            rec['route_'+key]=a.astype('i1')
            rec['signal_'+key]=gap[idx].astype('i1')
            rec['edit_'+key]=edit
            id=dict(seed=s,world=name,group=group,method=key)
            summary.append(dict(**id,early=hit[:,5:8].any(1).mean(),late=hit[:,8:].mean(),
               leave=((a[:,4]==old)&(a[:,5:8]!=old).any(1)).mean(),hit5=hit[:,4].mean(),
               hit6_12=hit[:,5:].mean(),risk6_12=risk[:,5:].mean(),actual6_12=actual[:,5:].mean(),
               risk=risk.mean(),actual=actual.mean(),wrong_edits=(edit&~useful).mean(),missed_good=(~edit&useful).mean(),
               **{f'gap{k}':(delta[:,4:]==k).mean() for k in range(1,8)}))
            for k in range(12):
                cycles.append(dict(**id,cycle=k+1,hit=hit[:,k].mean(),risk=risk[:,k].mean(),
                    actual=actual[:,k].mean(),edit=edit[:,k].mean(),positive=(gap[idx][:,k]>0).mean(),
                    move=(a[:,k]!=a[:,k-1]).mean() if k else '',
                    **{f'pos{r}':(a[:,k]==r).mean() for r in range(4)}))
        save(f'b{s}_{name}',**rec)
    return summary,cycles,diag(s,w)
if __name__=='__main__':
    d=draw();ss=[];cc=[];dd=[]
    for s,end in PAIRS:
        rows,cy,di=run(s,end,d)
        ss.extend(rows);cc.extend(cy);dd.extend(di)
        print(s,len(rows),len(cy),len(di))
    write('worlds',ss);write('cycles',cc);write('memory',dd)
