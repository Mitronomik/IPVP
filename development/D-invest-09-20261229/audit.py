"""Recompute closed-loop actions & costs from saved observations, without training or RNG."""
from neural import artifact,params,read,PAIRS
from decide import rows
import numpy as np
def check(a,b):
    if not np.allclose(a,b,rtol=0,atol=2e-13):raise ValueError((a,b))
def forward(x,w):
    for i in [0,2,4]:
        x=np.einsum('...i,ij->...j',x,w[i])+w[i+1]
        if i<4:x=np.tanh(x)
    return x
def verify_A():
    d=artifact('potential')
    for s in (71,83,97):
        z=read(f'scan{s}')
        for i in range(9,33):
            sl=slice(i-1,i+5)
            a=z['mask'+str(i)]
            z0=z['mask49']
            assert np.array_equal(a[:,sl].any(1),z0[:,sl].any(1))
            assert np.array_equal(a[:,sl].argmax(1),z0[:,sl].argmax(1))
            if i in (9,17,25):assert np.array_equal(a,artifact(f'exam{s}_t{i}_6')['route_own'][:,:,0])
            rate=next(r for r in rows('onsets') if int(r['seed'])==s and int(r['onset'])==i)
            check(float(rate['miss']),1-a[:,sl].any(1).mean())
            p=np.full(48,.03);p[sl]=.7
            b=np.where(d['shock']<p,d['b'][1],d['b'][0])
            check(z[f'signal{i}'],a*(d['a']-b))
    print('A: all 72 onsets including 9 previous masks and all first hits OK')
def verify_B():
    d=read('potential')
    ww=rows('worlds');tt=rows('cycles')
    ii=np.arange(512)[:,None];jj=np.arange(12)[None,:]
    t=np.arange(48).reshape(1,12,4)
    for s,end in PAIRS:
        w=params(read(f'net{s}'));e=params(artifact(f'net{end}_0',6))
        groups={};count=0
        for name in sorted({r['world'] for r in ww}):
            z=read(f'b{s}_{name}')
            if name.startswith('p') and name[1].isdigit():
                old=int(name[1])
                after=-1 if 'off' in name else (old+int(name[-1]))%4
                act=t%4==np.where(t<20,old,after)
            elif name.startswith('period'):act=t%int(name[6])==int(name[-1])
            elif name=='jitter':act=(t%4==d['jitter'][:,:,None])
            else:assert name=='empty';act=np.zeros_like(t,bool)
            assert np.all(act==z['active'])
            good=d['shock']<(.03+act*.77)
            assert np.array_equal(good,z['good'])
            b=np.take_along_axis(d['b'],good[None].astype(int),axis=0)[0]
            other=np.take_along_axis(d['other'],good[None].astype(int),axis=0)[0]
            q=d['q'];h=d['h']
            x=np.stack([q*2-1,h/9.6-2,q*0,q*0,1+q*0,
                         (q*b+(1-q)*d['a'])/12.8-2,((1-q)*b+q*d['a'])/12.8-2],-1)
            change=forward(x,e).argmin(-1)!=q
            assert np.array_equal(change,z['change'])
            for row in [r for r in ww if r['world']==name and int(r['seed'])==s]:
                akey=row['method'];count+=1
                a=z['route_'+akey].astype(int);idx=ii,jj,a
                assert ((a>=0)&(a<=3)).all() and a.shape==(512,12)
                sig=(d['a']-b)[idx];hit=z['active'][idx]
                assert np.array_equal(sig,z['signal_'+akey])
                if akey in ('own','mislabel'):
                    hist=np.zeros((512,12,6,5))
                    for lag in range(1,7):
                        label=(a[:,:-lag]+int(akey=='mislabel' and lag>1))%4
                        hist[:,lag:,lag-1,:4]=np.eye(4)[label]
                        hist[:,lag:,lag-1,4]=sig[:,:-lag]/12.8
                    o=forward(hist.reshape(512,12,30),w)
                    assert np.array_equal(o.argmax(-1),a)
                    check(1/(1+np.exp(-o)),z['prob' if akey=='own' else 'rotprob'])
                elif akey=='sham':
                    assert np.array_equal(a,read(f'b{s}_p{old}_off')['route_own'])
                    assert np.all((a==z['route_own'])|(np.cumsum(hit*(jj>=5),1)-hit*(jj>=5)>0))
                elif akey=='lock':
                    assert np.all(a[:,:5]==z['route_own'][:,:5]) and np.all(a[:,5:]==a[:,4:5])
                elif akey.startswith('react'):
                    k=4 if akey=='react5' else 0
                    if k:assert np.all(a[:,:5]==z['route_own'][:,:5])
                    else:assert np.all(a[:,0]==0)
                    assert np.all(a[:,k+1:]==(a[:,k:-1]+(sig[:,k:-1]<=0))%4)
                elif akey=='random':assert np.array_equal(a,d['random'])
                elif akey=='fixed':assert np.all(a==0)
                elif akey=='slide':assert np.all(a==(jj>=5))
                elif akey=='rotate':assert np.all(a==jj%4)
                else:raise ValueError(akey)
                probe=(t%4==a[...,None]);edit=change&probe
                assert np.array_equal(edit.any(-1),z['edit_'+akey])
                fee=edit*.010+probe*.025
                cost=(np.where(edit,np.where(good,.03,.37),.20)+fee).mean(-1)
                actual=(np.where(edit,other,d['fut'])/256+fee).mean(-1)
                grp=row['group']
                left=((a[:,4]==old)&(a[:,5:8]!=old).any(1)).mean() if grp in ('off','stable','shift') else 0
                met=dict(early=hit[:,5:8].any(1).mean(),late=hit[:,8:].mean(),leave=left,
                         hit6_12=hit[:,5:].mean(),risk6_12=cost[:,5:].mean(),actual6_12=actual[:,5:].mean(),
                         risk=cost.mean(),actual=actual.mean())
                for k,v in met.items():check(v,float(row[k]))
                groups.setdefault((grp,akey),[]).append(met)
        assert count==282
        def avg(g,k,m='own'):return np.mean([r[k] for r in groups[g,m]])
        stable=avg('stable','late');shift=avg('shift','late')
        cond1=stable>=.70 and shift>=.60 and shift-avg('shift','late','sham')>=.25
        cond2=avg('shift','early')>=.65 and avg('shift','leave')-avg('stable','leave')>=.20
        cond3=all(avg('shift','risk6_12')<avg('shift','risk6_12',m) for m in ['react','react5','lock','random','slide','fixed','rotate'])
        dd=[]
        for case in ('repeat','discover'):
            diff=[]
            for j in range(4):
                for i in range(4):
                    if i==j:continue
                    k=i if case=='repeat' else j
                    y=np.zeros((2,6,5));y[:,1:,i]=1;y[:,0,k]=1
                    y[:,:,4]=10/12.8;y[0,0,4]*=-1
                    if case=='discover':y[:,1:3,4]*=-1
                    v=1/(1+np.exp(-forward(y.reshape(2,30),w)[:,k]))
                    diff.append(v[1]-v[0])
            dd.append(np.mean(diff))
        cond4=min(dd)>=.15 and .21<=avg('jitter','hit6_12')<=.29
        dec=next(r for r in rows('decision') if int(r['seed'])==s)
        check(dd,[float(dec['repeat']),float(dec['discover'])])
        assert [str(c) for c in [cond1,cond2,cond3,cond4]]==[dec[f'C{i}'] for i in range(1,5)]
        assert str(all([cond1,cond2,cond3,cond4]))==dec['all_met']
        print('B:',s,count,'route sets verified; criteria',cond1,cond2,cond3,cond4)
    assert len(tt)==10152
if __name__=='__main__':verify_A();verify_B()
