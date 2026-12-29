"""Static tests, forced histories and endogenous sampling. Plans use only observed K."""
from model import *
NETS=['net'+str(s) for s in SEEDS]
EST=NETS+['filter','empirical']
METHODS=EST+['window8','react','always','never','oracle']
OFF=np.arange(-40,41)
I=np.arange(N)
def estimates(k,ws):
    b=np.full(len(k),.5)
    for z in k.T:b=update(b,z)
    return dict(**{m:predict(k,w) for m,w in ws.items()},filter=.50+.20*b,empirical=emp(k))
def static(ws):
    u=gen(0,1).random((4096,32,8))
    save('A',u=u)
    curves=[];diag=[]
    for j,q in enumerate([.5,.55,.6,.7]):
        k=(u<q).sum(2).astype('i1')
        rec=dict(k=k)
        for n in LENGTHS:
            x=k.copy();x[:,:32-n]=-1
            for m,p in estimates(x,ws).items():
                rec[f'{m}_{n}']=p
                curves.append(dict(method=m,q=q,n=n,mean=p.mean(),mae=np.abs(p-q).mean(),
                          mse=np.mean((p-q)**2),probe=(p>.55).mean(),utility=(2*q-1.10)*(p>.55).mean(),
                          **{f'p{b}':np.quantile(p,b/100) for b in (5,25,50,75,95)}))
        save(f'static{j}',**rec)
    for name,pairs in [('balanced',[(n,0) for n in LENGTHS]),('forced',[(16,d) for d in range(33)])]:
        hist=np.full((len(pairs),32),-1,dtype='i1')
        for i,(n,d) in enumerate(pairs):hist[i,max(0,32-d-n):32-d]=4
        for m,p in estimates(hist,ws).items():
            for (n,d),v in zip(pairs,p):
                diag.append(dict(method=m,condition=name,initial=n,skips=d,p=v,probe=int(v>.55)))
    write('static',curves);write('balanced',diag)
def rollout(q,k,m,w=None):
    seen=np.full(k.shape,-1,dtype='i1')
    acts=np.zeros(k.shape,bool)
    prediction=np.zeros(k.shape)
    b=np.full(N,.5);wait=np.zeros(N,int)
    hist=np.full((N,32),-1,dtype='i1')
    for t in range(96):
        p=None
        if w is not None:p=predict(hist,w)
        elif m=='filter':p=.5+.2*b
        elif m=='empirical':p=emp(seen[:,:t])
        elif m=='window8':p=emp(hist[:,-8:])
        elif m=='oracle':p=q[:,t]
        elif m=='always':a=np.ones(N,bool)
        elif m=='never':a=np.zeros(N,bool)
        elif m=='react':a=wait==0
        else:raise ValueError(m)
        if p is not None:
            prediction[:,t]=p
            a=p>.55
        acts[:,t]=a
        z=np.where(a,k[:,t],-1)
        seen[:,t]=z
        if m=='filter':b=update(b,z)
        if m=='react':wait=np.where(a,5*(z<5),wait-1)
        hist=np.column_stack((hist[:,1:],z))
    res=dict(a=acts,seen=seen)
    if p is not None:res['p']=prediction
    return res
def first(x):
    return np.where(x.any(1),x.argmax(1)+1,0)
def measure(name,m,r,q,t0,table,steps):
    a=r['a'];z=r['seen'];id=dict(world=name,method=m)
    expected=a*(2*q-1.1);observed=a*(z/4.-1.1)
    pause=np.zeros_like(a);resume=pause.copy()
    pause[:,2:]=~(a[:,2:]|a[:,1:-1]|a[:,:-2])
    resume[:,3:]=a[:,3:]&pause[:,2:-1]
    ix=I[:,None],t0[:,None]+OFF
    pre=pause[I,t0-1];post=a[ix][:,40:]
    delay=first(post)
    gap=first(pause[ix][:,42:56])
    stop=np.where(gap>0,gap+2,0)
    full_delay=first(a&(np.arange(96)>=t0[:,None]))
    full_delay=np.where(full_delay,full_delay-t0,0)
    rec=dict(**r,paused=pause,resumed=resume,pre=pre,first_after=full_delay,
             first_pause16=stop,late_count=post[:,24:32].sum(1).astype('i1'),
             total_fee=a.sum(1)*.1,total_expected=expected.sum(1),total_actual=observed.sum(1))
    save(f'{name}_{m}',**rec)
    def aggregate(x):return x[ix].mean(0)
    metrics=dict(probe=aggregate(a),expected=aggregate(expected),actual=aggregate(observed),
                 pause=aggregate(pause),resume=aggregate(resume),fee=aggregate(a)*.1)
    if 'p' in r:metrics['prediction']=aggregate(r['p'])
    for j,t in enumerate(OFF):
        steps.append(dict(**id,step=t+1,**{k:v[j] for k,v in metrics.items() if k!='prediction'},
                          prediction=metrics['prediction'][j] if 'prediction' in metrics else ''))
    line=dict(**id,probe=a.mean(),actual=observed.mean(),expected=expected.mean(),fee=.1*a.mean(),
              paused16=(stop>0).mean(),pre_n=pre.sum(),pre_pause=pre.mean(),
              return12=((delay>0)&(delay<=12)&pre).sum()/pre.sum() if pre.any() else '',
              return_joint=((delay>0)&(delay<=12)&pre).mean(),no_probe_after=(full_delay==0).mean(),
              active_late=(rec['late_count']>=6).mean())
    for lo in (1,9,17,25):
        for k in ('probe','fee','expected','actual'):
            line[f'{k}{lo}']=metrics[k][39+lo:47+lo].mean()
    table.append(line)
    return rec
def dynamic(ws):
    g=gen(0,2)
    boundary=g.integers(41,57,N);t0=boundary-1
    u=g.random((N,96,8))
    for j,v in enumerate(np.split(u,8,1)):save(f'U{j}',u=v)
    save('boundary',step=boundary)
    table=[];steps=[];pairs=[]
    for name,(before,after) in REGIMES.items():
        q=np.where(np.arange(96)>=t0[:,None],after,before)
        k=(u<q[:,:,None]).sum(2).astype('i1')
        for m in METHODS:
            r=rollout(q,k,m,ws.get(m))
            measure(name,m,r,q,t0,table,steps)
        print(name,len(METHODS),'methods stored',flush=True)
    for m in METHODS:
        d={k:read(k+'_'+m) for k in REGIMES}
        if m!='oracle':
            for n1,n2 in [('NN','NS'),('NN','NW'),('SS','SN')]:
                same=np.arange(96)<t0[:,None]
                assert np.array_equal(d[n1]['a'][same],d[n2]['a'][same])
                assert np.array_equal(d[n1]['first_after'],d[n2]['first_after'])
        def comparison(key,x,y):
            v=x.astype(float)-y
            pairs.append(dict(method=m,contrast=key,difference=v.mean(),se=v.std(ddof=1)/np.sqrt(N)))
        comparison('stop_SN_SS',d['SN']['first_pause16']>0,d['SS']['first_pause16']>0)
        comparison('probe_NS_NN',d['NS']['late_count']/8,d['NN']['late_count']/8)
        comparison('active_NS_NN',d['NS']['late_count']>=6,d['NN']['late_count']>=6)
        for metric in ('total_expected','total_actual'):
            for ctrl in ['always','never','empirical','window8','react','filter','oracle']:
                comparison(metric+'_'+ctrl,np.mean([d[k][metric] for k in MAIN],0)/96,
                           np.mean([read(k+'_'+ctrl)[metric] for k in MAIN],0)/96)
    write('summary',table);write('timeline',steps);write('paired',pairs)
if __name__=='__main__':
    ws={'net'+str(s):weights(s) for s in SEEDS}
    static(ws)
    dynamic(ws)
