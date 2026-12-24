"""Frozen metrics. Truth and roles are used by the evaluator only."""
from experiment import *
from itertools import product
def law(pars):
    # P(X code | regime, index of singleton, true bit).
    e,s,p,k=pars
    tab=np.zeros((6,2,8))
    for mode,c,y in product(range(2),range(3),range(2)):
        for event in product(range(2),repeat=4):
            prob=np.array([k if mode else 0,e,e,e])
            prob[c+1]=p if mode else s
            mass=np.where(event,prob,1-prob).prod()
            x=[y^event[j+1]^(event[0] if j!=c else 0) for j in range(3)]
            tab[3*mode+c,y,sum(v<<j for j,v in enumerate(x))]+=mass
    assert np.allclose(tab.sum(2),1)
    assert np.allclose(tab[:3].mean(1),tab[3:].mean(1),rtol=0,atol=2e-15)
    return tab
def reference(tab,first,repeat):
    joint=np.einsum('iyj,iyk->ijk',tab,tab)/2
    ll=np.log(joint[:,first[:-1],repeat]).sum(1)
    post=np.exp(ll-ll.max(0))
    prob=np.einsum('in,iyn->ny',post,tab[:,:,first[-1]])
    return (prob[:,1]>=prob[:,0]).astype('uint8')
def separate(first,repeat):
    scores=(bits(first[:-1])==bits(repeat)).sum(0)
    return bits(first[-1])[np.arange(len(scores)),scores.argmax(1)]
def unpack(d,group):
    v={k[len(group)+1:]:a for k,a in d.items() if k.startswith(group+'/')}
    first=v['first']
    x=bits(first[-1]);c=v['c']
    maj=(x.sum(1)>=2).astype('uint8')
    lone=x[np.arange(len(x)),c]
    special=lone!=maj
    split=(x.sum(1)>0)&(x.sum(1)<3)
    return v,x,c,maj,lone,special,split
def scores(v,maj,lone,q,split,ys,pred):
    a=pred==ys
    decision=pred[:,q]
    correct=ys[:,q]
    pair=correct==lone[q]
    assert pair.any() and (~pair).any()
    return dict(critical=a[:,q].mean(),S=a[0,q].mean(),P=a[1,q].mean(),
        pair_recall=(decision==correct)[pair].mean(),single_recall=(decision==correct)[~pair].mean(),
        support_S=(decision[0]==lone[q]).mean(),support_P=(decision[1]==lone[q]).mean(),
        switch=(decision[1]==lone[q]).mean()-(decision[0]==lone[q]).mean(),
        changed=(decision[0]!=decision[1]).mean(),all=a.mean(),disagree=a[:,split].mean(),
        unanimous=a[:,~split].mean(),unanimous_wrong=int((ys[:,~split]!=maj[~split]).sum()),
        triple_detected=int(((ys[:,~split]!=maj[~split])&a[:,~split]).sum()))
def criteria(v,c,q,ys,maj,pred,stats,majority,reset):
    min_n=min(int(((c==j)&q).sum()) for j in range(3))
    count=int((ys[:,q]!=maj[q]).sum())
    counts=2*int(q.sum())-count
    gains=[]
    for j in range(3):
        m=q&(c==j)
        gains.append((pred[:,m]==ys[:,m]).mean()-(maj[m]==ys[:,m]).mean())
    gm=stats['critical']-majority['critical']
    gr=stats['critical']-reset['critical']
    exposure=min_n>=150 and min(count,counts)>=300
    exact=stats['critical']>=.75 and min(stats['pair_recall'],stats['single_recall'])>=.65
    advantage=min(gm,gr)>=.15 and min(gains)>0
    history=stats['switch']>=.40 and reset['switch']==0.
    return dict(n=int(q.sum()),min_role=min_n,pair=count,single=counts,vs_majority=gm,vs_reset=gr,
        role0=gains[0],role1=gains[1],role2=gains[2],coverage=int(exposure),exact=int(exact),
        advantage=int(advantage),history=int(history),joint=int(exposure and exact and advantage and history))
def analyze(i,scene,results,check,curve,limits,forecasts):
    g=seed(i)
    for group,pars in (('main',MAIN),('transfer',OTHER)):
        v,x,c,maj,lone,q,split=unpack(scene,group)
        ys=np.stack([v['truth_'+tag][-1] for tag in ('S','P')])
        tab=law(pars)
        methods={'majority':np.stack([maj,maj]),'minority':np.stack([1-maj,1-maj]),
            'repeatability':np.stack([separate(v['first'],v[tag]) for tag in ('S','P')]),
            'bayes':np.stack([reference(tab,v['first'],v[tag]) for tag in ('S','P')])}
        forecasts[group+'/truth']=ys
        forecasts[group+'/critical']=q
        for arm in ARMS:
            methods[arm]=np.stack([v[arm+'/'+tag+'/answer'] for tag in ('S','P')])
            for j,tag in enumerate(('S','P')):
                assert np.array_equal(v[arm+'/'+tag+'/accused'],encode(x^methods[arm][j,:,None]))
            if group=='main':
                trace=np.stack([v[arm+'/'+tag+'/logits'] for tag in ('S','P')],axis=1)
                assert np.array_equal(trace[0,0],trace[0,1])
                methods[arm+'_reset']=(trace[0]>=0).astype('uint8')
                methods[arm+'_rotated']=np.stack([v[arm+'/'+tag+'/rotated']>=0 for tag in ('S','P')]).astype('uint8')
                for t in (0,1,2,4,8,12,16,24,32):
                    curve.append(dict(seed=g,arm=arm,past=t,**scores(v,maj,lone,q,split,ys,trace[t]>=0)))
        m={}
        for tag,pred in methods.items():
            forecasts[group+'/'+tag]=pred
            r=m[tag]=scores(v,maj,lone,q,split,ys,pred)
            results.append(dict(seed=g,group=group,method=tag,**r))
        if group=='main':
            for arm in ARMS:
                check.append(dict(seed=g,arm=arm,**m[arm],**criteria(v,c,q,ys,maj,methods[arm],m[arm],m['majority'],m[arm+'_reset'])))
    v,x,c,maj,lone,q,split=unpack(scene,'twins')
    u=v['U'][-1];w=v['V'][-1];z=u!=w
    for arm in ARMS:
        b=v[arm+'/past/answer']
        for k,r in [('opposite',z),('opposite_split',z&q),('all',np.ones(W,bool))]:
            au=(b[r]==u[r]).mean();aw=(b[r]==w[r]).mean()
            if k!='all':assert abs(au+aw-1)<1.e-14
            limits.append(dict(seed=g,arm=arm,subset=k,n_items=int(r.sum()),U=au,V=aw,mean_accuracy=(au+aw)/2))
