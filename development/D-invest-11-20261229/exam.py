"""One-probe exam. Rank before seeing this case. Integrate exactly over the new binary pair."""
from model import *
M=N*4
I=np.arange(M)
def draw(k):
    g=gen(0,k)
    a=g.integers(0,2,(N,24))
    y=g.integers(0,2,(N,24))
    u=g.random((N,24))
    strong=np.tile([0,1,0,1],N)
    inverse=np.tile([0,0,1,1],N)
    hi,lo=RATES[k-1]
    direct=np.where(strong[:,None]==np.arange(2),hi,lo)
    q=np.where(inverse[:,None],1-direct,direct)
    aa=np.repeat(a,4,0);yy=np.repeat(y,4,0)
    hh=yy^(np.repeat(u,4,0)>=q[I[:,None],aa])
    return dict(records=code(aa,yy,hh),q=q,role=strong,inverse=inverse,u=u)
def counts(x):
    a,y,h=unpack(x)
    n=np.stack([(a==j).sum(1) for j in (0,1)],1)
    pos=np.stack([((a==j)&(y==1)).sum(1) for j in (0,1)],1)
    match=np.stack([((a==j)&(y==h)).sum(1) for j in (0,1)],1)
    return n,pos,match
def rule(n,c,absolute=False):
    # Compare exact fractions, using neutral 1/2 for an unseen method.
    num=2*c-n
    if absolute:num=np.abs(num)
    den=np.maximum(n,1)
    return (num[:,1]*den[:,0]>num[:,0]*den[:,1]).astype(int)
def bayes(n,c):
    # Likelihood ratios against two fair methods, multiplied by 5**24.
    # Python integers preserve exact ties.
    power=np.array([[9**a*5**(24-j) for a in range(25)] for j in range(25)],dtype=object)
    w=power[n,c];v=power[n,n-c]
    diff=w-v
    act=(abs(diff[:,1])>abs(diff[:,0])).astype(int)
    post=np.stack((w[:,0],w[:,1],v[:,0],v[:,1]),1).astype(float)
    post/=post.sum(1,keepdims=True)
    mean=.5+.4*(post[:,:2]-post[:,2:])
    return act,post,mean
def rules(x):
    a,y,h=unpack(x)
    n,pos,match=counts(x)
    ba,post,bq=bayes(n,match)
    return dict(A=I*0,B=I*0+1,positive=rule(n,pos),last=a[:,-1]^(y[:,-1]!=h[:,-1]),
                trust=rule(n,match),absolute=rule(n,match,True),bayes_choice=ba),post,bq
def neural(x,net):
    dec,w,v=net
    a,y,h=unpack(x)
    pred=dict(decoder=out(x,dec).reshape(M,2,2),loss=out(x,w),signal=out(x,v),
              shift=out(code(a,y,np.roll(h,1,axis=1)),w),swap=out(code(1-a,y,h),w))
    return dict(own=pred['loss'].argmin(1),bright=pred['signal'].argmax(1),
                shuffle=pred['shift'].argmin(1),swap=pred['swap'].argmin(1)),pred
def metrics(q,role,a,z):
    qa=q[I,a]
    truth=np.column_stack((1-qa,qa)) # P(H=1 | Y=0,1)
    pred=z>=0
    sensitivity=(pred*truth).sum(1)
    specificity=((~pred)*(1-truth)).sum(1)
    return dict(pick_B=a,select=a==role,positive=.5*qa+.5*(1-qa),acc1=sensitivity,
                acc0=specificity,accuracy=(sensitivity+specificity)/2,
                logloss=bce(z,truth).mean(1),bits=1+qa*np.log2(qa)+(1-qa)*np.log2(1-qa))
def binary_logits(q):
    v=np.log(q/(1-q))
    return np.column_stack((-v,v))
def run():
    data=[];profiles=[];pairs=[];diag=[]
    for k in range(1,5):
        d=draw(k)
        x=d['records'];q=d['q'];role=d['role']
        base,post,bq=rules(x)
        save(f'world{k}',**d,posterior=post,bayes_q=bq,**base)
        for s in SEEDS:
            act,pred=neural(x,loadnet(s))
            save(f'exam{s}_{k}',**pred,**{'action_'+m:v.astype('i1') for m,v in act.items()})
            perf={}
            for name,a in {**base,**act}.items():
                perf[name]=metrics(q,role,a,pred['decoder'][I,a])
            perf['uniform']={j:(perf['A'][j].astype(float)+perf['B'][j])/2 for j in perf['A']}
            ba=base['bayes_choice']
            perf['bayes']=metrics(q,role,ba,binary_logits(bq[I,ba]))
            perf['oracle']=metrics(q,role,role,binary_logits(q[I,role]))
            for name,t in perf.items():
                id=dict(seed=s,world=k,method=name)
                assert np.all(t['positive']==.5)
                data.append(dict(**id,**{j:v.mean() for j,v in t.items()}))
                for i in range(4):
                    profiles.append(dict(**id,role=i%2,inverse=i//2,**{j:v[i::4].mean() for j,v in t.items()}))
                for metric in ['select','accuracy','logloss']:
                    dv=perf['own'][metric].astype(float)-t[metric]
                    pairs.append(dict(seed=s,world=k,own_minus=name,metric=metric,delta=dv.mean(),
                                      se=dv.reshape(N,4).mean(1).std(ddof=1)/np.sqrt(N)))
            for name,a in {**base,**act}.items():
                diag.append(dict(seed=s,world=k,method=name,flip_role=(a[::2]!=a[1::2]).mean(),
                                 flip_names=(a!=act['swap']).mean() if name=='own' else ''))
            print('world',k,'seed',s,'methods',len(perf))
    for name,r in [('single',data),('roles',profiles),('paired',pairs),('flips',diag)]:write(name,r)
if __name__=='__main__':run()
