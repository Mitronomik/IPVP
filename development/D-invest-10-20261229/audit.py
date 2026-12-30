"""Saved-only cross-check. Does not use model, training, generation or evaluation modules."""
import numpy as np
import csv
def read(n):
    with np.load(f'raw/{n}.npz') as f:return dict(f)
def table(n):
    with open('results/'+n+'.csv') as f:return list(csv.DictReader(f))
def equal(x,y):np.testing.assert_array_equal(x,y)
def close(x,y):np.testing.assert_allclose(x,y,atol=2e-13,rtol=0)
def infer(net,dense,sparse,lure,key):
    x=np.hstack([dense,sparse,(lure[:,None]==np.arange(1,13))]).astype(float)
    for i in [0,2,4]:
        x=np.einsum('ij,jk->ik',x,net[key+str(i)])+net[key+str(i+1)]
        if i!=4:x=np.tanh(x)
    return 1/(1+np.exp(-x))
def bayes(d):
    # Direct probability products instead of log likelihoods.
    l=[];active=[]
    for p,r in d['pr']:
        rate=np.where((np.arange(-35,1)-r)%p==0,.9,.05)
        l.append(np.where(d['dense'],rate,1-rate).prod(1)/(p-1))
        active.append((np.arange(361,373)-r)%p==0)
    post=np.stack(l,1)
    post/=post.sum(1,keepdims=True)
    close(post,d['post'])
    target=post@np.array(active)
    target[np.arange(4096),d['L']-1]=0
    close(target,d['bayes'])
def audit():
    R=table('periods')
    M=sorted({v['method'] for v in R})
    assert len(M)==14 and len(R)==378
    stats={};n=0
    base=(4,5,6,8,10,12);test=(3,15,20)
    for p in base+test:
        d=read(f'world{p}')
        assert np.all(d['p']==p) and np.all((d['r']>0)&(d['r']<p))
        assert not np.any((np.array([120,240,360])-d['r'][:,None])%p==0)
        bayes(d)
        i=np.arange(4096);L=d['L'];phase=d['r']
        avail=np.arange(361,373)!=360+L[:,None]
        info=((np.arange(361,373)-phase[:,None])%p==0)&avail
        j0=dict(random=d['rand'],skip=d['skip'],fixed=i*0+1,rotation=i%12+1,flash=L,
                old=i*0,bayes=d['bayes'].argmax(1)+1)
        for k in ['interval','replay','oracle']:j0[k]=d['skip'].copy()
        for h in i:
            ticks=np.flatnonzero(d['dense'][h])-35
            menu=[a for a in range(1,13) if a!=L[h]]
            j0['oracle'][h]=next((a for a in menu if info[h,a-1]),menu[0])
            j0['replay'][h]=next((a for a in menu if a-12 in ticks),d['skip'][h])
            if len(ticks)>=2:
                dt=ticks[-1]-ticks[-2]
                j0['interval'][h]=next((a for a in menu if (360+a-ticks[-1])%dt==0),d['skip'][h])
        for s in [163,181,199]:
            z=read(f'exam{s}_{p}');net=read(f'net{s}')
            w,b=read(f'decoder{s}')['params']
            assert b-w<0<=b+w
            for key in ['own','bright','shuffle','blank']+(['clear','cover'] if p<=6 and p!=3 else []):
                dense=d['dense']
                if key=='shuffle':dense=dense[i-1]
                if key=='blank':dense=dense*0
                x=d['p'] if key=='clear' else phase if key=='cover' else L
                out=infer(net,dense,d['sparse'],x,'bright' if key=='bright' else 'choose')
                close(out,z[key]);equal(out.argmax(1)+1,z[key+'_j'])
            for m in M:
                a=z[m+'_j']
                if m in j0:equal(a,j0[m])
                assert (a==0).all() if m=='old' else ((a>=1)&(a<=12)).all()
                hit=((360+a-phase)%p==0)&(a!=L)&(a>0)
                equal(hit,z[m+'_hit'])
                u=d['u'][i,a-1]
                y0=u<np.where(a==L,.98,.05)
                y1=np.where(hit,u<.9,y0)
                if m=='old':y0=y1=d['sparse'][:,-1]
                for k,v in enumerate([y0,y1]):
                    equal(v,z[m+'_y'+str(k)]);equal(v,z[m+'_pred'+str(k)])
                assert not np.any((y0!=y1)&~hit)
                row=next(r for r in R if int(r['seed'])==s and int(r['period'])==p and r['method']==m)
                acc=.5+.5*(y1.mean()-y0.mean())
                for k,v in dict(available=info.any(1).mean(),hit=hit.mean(),accuracy=acc,expected=.5+.425*hit.mean(),
                                acc1=y1.mean(),acc0=1-y0.mean(),flash=(a==L).mean()).items():close(float(row[k]),v)
                stats[s,p,m]=[hit.mean(),acc,(a==L).mean()]
                n+=1
        print(p,'posterior, histories, predictions, controls and paired outcomes OK')
    for s in (163,181,199):
        q={m:np.mean([stats[s,p,m] for p in base],axis=0) for m in M}
        h,a,l=q['own']
        c1=h>=.55 and h-q['skip'][0]>=.2 and h-q['shuffle'][0]>=.15
        c2=a>=.72 and l<=.05 and a>max(q[m][1] for m in ('skip','rotation','bright'))
        better=lambda ps:all(stats[s,p,'own'][0]>stats[s,p,'skip'][0] for p in ps)
        flag=c1 and c2 and better(base)
        strong=flag and better(test) and h>q['interval'][0] and h>q['replay'][0]
        row=next(r for r in table('decision') if int(r['seed'])==s)
        assert [row[k] for k in ('C1','C2','C3','base','strong')]==list(map(str,(c1,c2,better(base),flag,strong)))
        print(s,'base',flag,'strong',strong)
    assert n==378
    print(n,'primary and control sets OK')
if __name__=='__main__':audit()
