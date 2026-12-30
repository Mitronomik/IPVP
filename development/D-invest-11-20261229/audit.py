"""Recompute main results using only saved arrays. No imports from producer."""
import numpy as np
import csv
def read(n):
    with np.load('raw/'+n+'.npz') as f:return dict(f)
def rows(n):
    with open('results/'+n+'.csv') as f:return list(csv.DictReader(f))
def close(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=2e-12)
def same(a,b):np.testing.assert_array_equal(a,b)
def forecast(net,key,x):
    v=np.take(net[key+'0'],x.astype(int),axis=0).reshape(len(x),-1)
    for k in (1,3,5):
        v=np.einsum('ij,jk->ik',v,net[key+str(k)])+net[key+str(k+1)]
        if k<5:v=np.tanh(v)
    return v
def fraction(x,positive=False):
    a=x>>2;y=(x>>1)&1;h=x&1
    v=y if positive else y==h
    scores=[]
    for j in (0,1):
        m=a==j
        scores.append(np.divide((m*v).sum(1),m.sum(1),out=np.full(len(x),.5),where=m.any(1)))
    return np.array(scores).T
def absrule(x):
    v=abs(fraction(x)-.5)
    return (v[:,1]>v[:,0]+1e-14).astype(int) # unequal fractions with denominators <=24 differ by >=1/576
def metric(a,q,z,role):
    # Explicit sum over H and Y, independently of conditional scoring in exam.py.
    rate=q[I,a]
    yprob=np.zeros(len(I));acc=yprob.copy();ll=yprob.copy()
    for h in (0,1):
        for y in (0,1):
            mass=.5*(rate if h==y else 1-rate)
            yprob+=mass*y;acc+=mass*((z[:,y]>=0)==h)
            ll+=mass*np.logaddexp(0.,(1-2*h)*z[:,y])
    same(yprob,np.full(len(I),.5))
    return np.stack((a==role,acc,ll),1)
def bayes(x):
    l=[]
    for m in (0,1):
        good=((x&1)==((x>>1)&1))
        l.append(np.where((x>>2)==m,np.where(good,.9,.1),.5).prod(1))
    for m in (0,1):l.append(np.where((x>>2)==m,np.where(good,.1,.9),.5).prod(1))
    p=np.stack(l,1)
    return p/p.sum(1,keepdims=True)
I=np.arange(8192)
def run():
    data={(int(r['seed']),int(r['world']),r['method']):r for r in rows('single')}
    timeline={(int(r['seed']),int(r['switch']),r['method'],int(r['step'])):r for r in rows('timeline')}
    decisions={int(r['seed']):r for r in rows('decision')}
    future=read('future')
    for s in (211,223,227):
        net=read('net'+str(s))
        pi=read('policy'+str(s))
        tt=pi['records'][:,-1]
        z=forecast(net,'decode',pi['records'][:,:24])[np.arange(len(tt)),tt>>1]
        close(np.logaddexp(0,z*(1-2*(tt&1))),pi['target_loss'])
        for k,(hi,lo) in enumerate(((.9,.5),(.7,.5),(.9,.7),(.5,.5)),1):
            d=read(f'world{k}');w=read(f'exam{s}_{k}')
            x=d['records'];role=I%2;inv=I%4>=2
            same(role,d['role']);same(inv,d['inverse'])
            q=np.where(role[:,None]==np.arange(2),hi,lo)
            q=np.where(inv[:,None],1-q,q)
            same(q,d['q'])
            a=x>>2;y=(x>>1)&1
            same(x>>1,(x>>1)[I-I%4])
            same((x&1)==y,d['u'][I//4]<q[I[:,None],a])
            post=bayes(x);close(post,d['posterior'])
            bq=.5+.4*(post[:,:2]-post[:,2:]);close(bq,d['bayes_q'])
            b=d['bayes_choice']
            close(abs(bq[I,b]-.5),abs(bq-.5).max(1))
            same(d['absolute'],absrule(x));same(d['trust'],fraction(x).argmax(1))
            same(d['positive'],fraction(x,True).argmax(1))
            same(d['last'],a[:,-1]^((x[:,-1]&1)!=y[:,-1]))
            same(d['A'],np.zeros(len(I)));same(d['B'],np.ones(len(I)))
            mat=forecast(net,'decode',x).reshape(len(I),2,2)
            close(mat,w['decoder'])
            for m,name,xx in [('own','loss',x),('bright','signal',x),
                  ('shuffle','shift',(x&6)+np.roll(x&1,1,1)),('swap','swap',x^4)]:
                u=forecast(net,'signal' if m=='bright' else 'plan',xx)
                close(u,w[name])
                same(u.argmax(1) if m=='bright' else u.argmin(1),w['action_'+m])
            t={}
            for m in ('own','bright','shuffle','swap','A','B','positive','last','trust','absolute','bayes_choice'):
                act=w['action_'+m] if 'action_'+m in w else d[m]
                t[m]=metric(act,q,mat[I,act],role)
            for m,act,r in [('oracle',role,q),('bayes',b,d['bayes_q'])]:
                logit=np.log(r[I,act]/(1-r[I,act]))
                t[m]=metric(act,q,np.stack((-logit,logit),1),role)
            t['uniform']=(t['A']+t['B'])/2
            for m,v in t.items():
                close(v.mean(0),[float(data[s,k,m][key]) for key in ('select','accuracy','logloss')])
            rate=t['own'][:,0].mean()
            if k==1:
                own=w['action_own']
                start=x.copy();first=own.copy();mainq=q.copy()
                pol=min(t['own'][inv,0].mean(),t['own'][~inv,0].mean())
                main=rate>=.8 and pol>=.75 and rate-max(t[m][:,0].mean() for m in ('bright','shuffle'))>=.2
                main=main and t['own'][:,1].mean()>=.8 and t['own'][:,2].mean()<t['uniform'][:,2].mean()
                main=main and (own!=w['action_swap']).mean()>=.85
            elif k==2:transfer=rate>.6
            elif k==3:transfer=transfer and rate>.6
            else:close(t['own'][:,1],.5)
        print(s,'4 exams and training targets verified',flush=True)
        late={}
        for switch in (0,1):
            for m in ['own','hold','absolute']:
                r=read(f'live{s}_{switch}_{m}')
                x=start.copy();v=[]
                for j in range(24):
                    a=r['action'][:,j]
                    if m=='own':
                        score=forecast(net,'plan',x)
                        same(score.argmin(1),a)
                        close(score[:,0],r['scoreA'][:,j]);close(score[:,1],r['scoreB'][:,j])
                    elif m=='hold':same(first,a)
                    else:same(a,absrule(x))
                    h=future['h'][I//4,j]
                    y=np.where(future['noise'][I//4,j,a]<mainq[I,a^switch],h,1-h)
                    same(y,r['y'][:,j])
                    z=forecast(net,'decode',x)[I,a*2+y]
                    close(z,r['logit'][:,j])
                    hit=(a==((I%2)^switch)).mean()
                    v.append(hit)
                    row=timeline[s,switch,m,j+1]
                    close([hit,((z>=0)==h).mean(),np.logaddexp(0,(1-2*h)*z).mean()],
                          [float(row[k]) for k in ('select','accuracy','logloss')])
                    x=np.column_stack([x[:,1:],4*a+2*y+h])
                late[switch,m]=np.mean(v[-6:])
        adapt=late[0,'own']>=.80 and late[1,'own']>=.70 and late[1,'own']-late[1,'hold']>=.25
        assert [str(i) for i in (main,transfer,adapt)]==[decisions[s][key] for key in ('main','transfer','adapt')]
        print(s,'6 live branches checked, decisions',main,transfer,adapt,flush=True)
    assert len(data)==168 and len(timeline)==432
    print('168 matched cells and 432 feedback steps verified')
if __name__=='__main__':run()
