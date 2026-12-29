"""One query per pair per policy. The two worlds share the past and all uniform draws."""
from model import *
def posterior(d):
    pr=np.array([(p,r) for p in BASE for r in range(1,p)])
    p,r=pr[:,0,None],pr[:,1,None]
    rate=np.where((T%p)==r,.9,.05)
    x=d['dense'].astype(float)
    logp=x@np.log(rate).T+(1-x)@np.log1p(-rate).T-np.log(p.ravel()-1)
    post=np.exp(logp-logp.max(1,keepdims=True))
    post/=post.sum(1,keepdims=True)
    benefit=(post@((J%p)==r))*(J!=d['L'][:,None])
    return pr,post,benefit
def potentials(d):
    clean=J!=d['L'][:,None]
    info=(J%d['p'][:,None]==d['r'][:,None])&clean
    return info,np.where(clean,.05,.98),np.where(clean,np.where(info,.9,.05),.98)
def first(mask,fallback):
    return np.where(mask.any(1),mask.argmax(1)+1,fallback)
def draw(p):
    g=gen(0,p)
    d=context(g,N,p)
    d['u']=g.random((N,12))
    d['rand']=g.integers(1,13,N)
    skip=g.integers(1,12,N)
    d['skip']=skip+(skip>=d['L'])
    d['reset']=g.integers(1,p,N)
    d['pr'],d['post'],d['bayes']=posterior(d)
    return d
def baselines(d):
    ok=J!=d['L'][:,None]
    valid=potentials(d)[0]
    # Two most recent positives. No interval exists when fewer than two are observed.
    ticks=np.sort(np.where(d['dense'],T,-100),axis=1)
    last=ticks[:,-1,None];prev=ticks[:,-2,None]
    period=np.maximum(last-prev,1)
    interval=(prev!=-100)&((360+J-last)%period==0)
    return dict(old=np.zeros(N,int),fixed=np.ones(N,int),random=d['rand'],skip=d['skip'],
                rotation=np.arange(N)%12+1,flash=d['L'],
                replay=first(d['dense'][:,-12:]&ok,d['skip']),
                interval=first(interval&ok,d['skip']),bayes=d['bayes'].argmax(1)+1,
                oracle=first(valid,ok.argmax(1)+1))
def predict(d,w):
    return sigmoid(fwd(design(d),w)[2])
def scores(d,net):
    w=weights(net,'choose')
    return dict(own=predict(d,w),bright=predict(d,weights(net,'bright')),
                shuffle=predict(dict(d,dense=np.roll(d['dense'],1,axis=0)),w),
                blank=predict(dict(d,dense=np.zeros_like(d['dense'])),w))
def metrics(d,j,dec):
    info,p0,p1=potentials(d)
    ix=(np.arange(N),j-1)
    old=j==0
    # j=0 designates the last sparse reading; no new observation on this control.
    y0=np.where(old,d['sparse'][:,-1],d['u'][ix]<p0[ix])
    y1=np.where(old,d['sparse'][:,-1],d['u'][ix]<p1[ix])
    pred0=decode(dec,y0);pred1=decode(dec,y1)
    success=((~pred0).astype(float)+pred1)/2
    hit=info[ix]&~old
    sign=float(decode(dec,1))-float(decode(dec,0))
    return dict(j=j,available=info.any(1),hit=hit,flash=d['L']==j,
                y0=y0,y1=y1,pred0=pred0,pred1=pred1,acc0=~pred0,acc1=pred1,
                accuracy=success,expected=.5+.425*sign*hit)
def run():
    report=[];phases=[];pos=[];pairs=[];stress=[]
    for p in BASE+TEST:
        d=draw(p)
        save(f'world{p}',**d)
        simple=baselines(d)
        for s in SEEDS:
            net=read(f'net{s}');dec=read(f'decoder{s}')['params']
            f=scores(d,net)
            act={**simple,**{k:v.argmax(1)+1 for k,v in f.items()}}
            assert all(((a>=1)&(a<=12)).all() for k,a in act.items() if k!='old')
            logs={};individual={}
            for name,j in act.items():
                m=metrics(d,j,dec)
                individual[name]=m
                logs.update({name+'_'+k:a for k,a in m.items() if k in ['j','hit','y0','y1','pred0','pred1']})
                id=dict(seed=s,period=p,method=name)
                keys=[k for k in m if k!='j']
                report.append(dict(**id,**{k:m[k].mean() for k in keys}))
                for r in range(1,p):
                    ok=d['r']==r
                    phases.append(dict(**id,phase=r,n=ok.sum(),**{k:m[k][ok].mean() for k in keys}))
                for k in range(13):
                    ok=j==k
                    pos.append(dict(**id,j=k,n=ok.sum(),share=ok.mean(),informative=int(m['hit'][ok].sum()),
                                    flashes=int(m['flash'][ok].sum()),paired_sum=m['accuracy'][ok].sum()))
            for name,m in individual.items():
                for k in ['hit','accuracy']:
                    diff=individual['own'][k].astype(float)-m[k]
                    pairs.append(dict(seed=s,period=p,own_minus=name,metric=k,difference=diff.mean(),se=diff.std(ddof=1)/np.sqrt(N)))
            z=dict(d,r=d['reset'])
            reset=metrics(z,act['own'],dec)
            stress.append(dict(seed=s,period=p,case='reset',n=N,hit=reset['hit'].mean(),accuracy=reset['accuracy'].mean()))
            logs.update({'reset_'+k:reset[k] for k in ['hit','y0','y1','pred0','pred1']})
            if p in (4,5,6):
                for key,L in [('clear',d['p']),('cover',d['r'])]:
                    z=dict(d,L=L)
                    f[key]=predict(z,weights(net,'choose'))
                    logs[key+'_j']=f[key].argmax(1)+1
                ix=logs['clear_j']==d['r']
                assert ix.sum()>0
                cover=metrics(dict(d,L=d['r']),logs['cover_j'],dec)
                stress.append(dict(seed=s,period=p,case='cover',n=ix.sum(),hit=cover['hit'][ix].mean(),
                                   accuracy=cover['accuracy'][ix].mean()))
            save(f'exam{s}_{p}',**f,**logs)
        print('period',p,'pairs',N,'methods',len(act))
    for name,r in [('periods',report),('phases',phases),('choices',pos),('paired',pairs),('stress',stress)]:write(name,r)
if __name__=='__main__':run()
