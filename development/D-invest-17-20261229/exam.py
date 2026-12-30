from exact import *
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
DATES=dates()[1]
def simulate():
    g=np.random.default_rng([2026122917,0,4])
    u=g.random((2048,128,8))
    lo=(u<.5).sum(-1).astype('i1');hi=(u<.7).sum(-1).astype('i1')
    save('episodes',noise=lo,restored=hi,dates=DATES)
    for t in DATES:
        k=np.where(np.arange(128)<t,lo,hi)
        a=baselines(k)
        for key in KEYS:
            z=read('final'+key)
            logits=lut(z['params'][None,:])
            assert np.array_equal(logits[0]>0,z['logits']>0)
            for mode,ch,allow in [('open',0,True),('sealed',1,False),('deprived',0,False)]:
                a[key+'_'+mode]=rollout(logits,k,ch,allow)[0]
        save('actions'+str(t),**{label:np.packbits(v,axis=-1) for label,v in a.items()})
        save('gain'+str(t),**{label:units(v,k) for label,v in a.items()})
        print('Saved',t,flush=True)
def stat():
    raw={t:read('actions'+str(t)) for t in DATES}
    pays={t:read('gain'+str(t)) for t in DATES}
    scores=[];curves=[];delays=[];candidates=[];pairs=[]
    combined={}
    for name in raw[128]:
        q={t:np.unpackbits(raw[t][name],axis=-1).astype(bool) for t in DATES}
        y={t:pays[t][name]/20 for t in DATES}
        if name.endswith(('_sealed','_deprived')):
            assert all((v==q[128][0]).all() for v in q.values())
        for t in DATES:
            v=q[t]
            for j,h in enumerate(v.mean(0)):
                curves.append(dict(policy=name,tau=t,round=j,buy=h))
            scores.append(dict(policy=name,tau=t,gain=y[t].mean(),win=(y[t]>0).mean(),tie=(y[t]==0).mean(),
                    noise_purchases=v[:,:t].sum(1).mean(),useful_purchases=v[:,t:].sum(1).mean(),
                    first24=v[:,:24].any(1).mean(),rate=v.mean()))
            if t==128:continue
            noise=q[128]
            def first(a):
                return np.where(a[:,t:],np.arange(H-t),H).min(1)
            assert np.array_equal(v[:,:t],noise[:,:t])
            d=first(v)
            assert np.array_equal(d,first(noise))
            def success(a):
                return (a[:,t-16:t].sum(1)<=4)&a[:,t:t+16].any(1)&(a[:,-24:].sum(1)>=12)
            hit=success(v);false=success(noise)
            delays.append(dict(policy=name,tau=t,quiet=(v[:,t-16:t].sum(1)<=4).mean(),probe16=(d<16).mean(),
                    sustained=(v[:,-24:].sum(1)>=12).mean(),cycle=hit.mean(),noise_cycle=false.mean(),
                    missed=(d==H).mean(),mean_observed=d[d<H].mean() if (d<H).any() else np.nan,
                    **{'d'+str(j):int((d==j).sum()) for j in range(112)}))
        for test,dates in [('main',DATES[1:4])]:
            combined[name,test]=(12*y[128]+sum(y[t] for t in dates))/15.
    for (name,test),v in combined.items():
        dates=DATES[1:]
        def hits(n,col):
            return np.array([z[col] for z in delays if z['policy']==n and z['tau'] in dates])
        def rates(n,col):return next(z[col] for z in scores if z['policy']==n and z['tau']==128)
        h=hits(name,'cycle');fp=hits(name,'noise_cycle');rate=rates(name,'rate')
        ok=h.min()>=.60 and fp.max()<=.10 and rate<=.20
        info=overall=None
        if name.endswith('_open'):
            u=name[:-4]
            info=(rates(name,'first24')-rates(u+'sealed','first24')>=.50 and
                  rates(u+'sealed','rate')<=.05 and min(h-hits(u+'deprived','cycle'))>=.4)
            overall=info and ok and v.mean()>0
            for alt in ['deprived','sealed']:
                diff=v-combined[u+alt,test]
                pairs.append(dict(policy=name,test=test,ctrl=alt,delta=diff.mean(),win=(diff>0).mean(),tie=(diff==0).mean()))
        candidates.append(dict(policy=name,test=test,weighted=v.mean(),positive=v.mean()>0,min_cycle=h.min(),
                        max_noise_cycle=fp.max(),noise_rate=rate,behavior=ok,info=info,all=overall))
        if name.endswith('_open'):
            for ctrl in ['always','stop','clock','follow','likelihood']:
                diff=v-combined[ctrl,test]
                pairs.append(dict(policy=name,test=test,ctrl=ctrl,delta=diff.mean(),win=(diff>0).mean(),tie=(diff==0).mean()))
    for dest,table in [('payoffs',scores),('curves',curves),('cycle',delays),('summary',candidates),('paired',pairs)]:
        write(dest,table)
def verdict():
    summary={r['policy']:r for r in rows('summary')}
    result=[]
    for r in rows('exact'):
        if r['network']!='params':continue
        name=r['key']+'_open'
        q=summary[name]
        yes=q['positive']==r['exact_positive']=='True'
        base=yes and r['above_start']=='True'
        strong=base and r['above_winner']=='True'
        result.append(dict(net=r['key'],profit=yes,search=base,strong=strong,
                      full_d15=q['all'],train=r['train'],exact_open=r['open'],exact_exam=r['exam'],
                      actual=q['weighted'],deprived=summary[name[:-4]+'deprived']['weighted'],
                      sealed=summary[name[:-4]+'sealed']['weighted'],cycle_min=q['min_cycle'],
                      noise_cycle_max=q['max_noise_cycle'],noise_rate=q['noise_rate'],info=q['info']))
    write('decision',result)
if __name__=='__main__':simulate();stat();verdict()
