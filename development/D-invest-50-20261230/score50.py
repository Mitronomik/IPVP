"""Declared paired contrasts. Indices of each retained controlled pair are kept."""
from trials import *
import json
from collections import defaultdict
def avg(x):
    return float(np.mean(x)) if np.size(x) else ''
def onepair(actions,idx):
    t,L,R=idx
    left,right=actions[:,t,L],actions[:,t,R]
    pos=(left==0)&(right==1)
    neg=(left==1)&(right==0)
    return dict(n=len(t),right0=avg(pos[0]),right1=avg(pos[1]),reverse0=avg(neg[0]),reverse1=avg(neg[1]),
        same0=avg(left[0]==right[0]),same1=avg(left[1]==right[1]),
        correct=avg(pos.all(0)),reverse=avg(neg.all(0)),change=avg((left!=right).any(0)),
        Fboth=avg((left==0).all(0)),Iboth=avg((right==1).all(0)))
def pairs(meta,a,s,K,out):
    info=dict(**meta,K=K)
    d=read(f'templates{a}{K}');r=read(f'pair{a}{s}_{K}')
    delta=d['delta'];o=r['o'];l=r['l']
    t,L,R=np.where((delta[:,:,None]>0)&(delta[:,None,:]<0))
    assert len(t)==25*len(delta)
    same=(o[t,L]==o[t,R])&(l[t,L]==l[t,R])
    conflict=(o[t,L]!=l[t,L])&(o[t,R]!=l[t,R])
    keep=same&conflict
    np.testing.assert_array_equal(r['inputs'][t[keep],L[keep]],r['inputs'][t[keep],R[keep]])
    save(f'index{a}{s}_{K}',template=t.astype('i2'),left=L.astype('i1'),right=R.astype('i1'),same=same,conflict=conflict)
    pair=(t[keep],L[keep],R[keep]);n=keep.sum()
    info['templates']=len(delta);info['covered']=len(np.unique(t[keep]))
    access=r['score']
    rec=dict(**info,candidates=len(t),same=same.sum(),conflicts=conflict.sum(),exact=n,
             probe_state=avg((access*delta)[delta!=0]>0),probe_all=avg((access[t,L]>0)&(access[t,R]<0)),
             probe_exact=avg(((access[t,L]>0)&(access[t,R]<0))[keep]))
    out['support'].append(rec)
    vals={}
    for mode,idx in [('live',pair),('fixed',(t,L,R))]:
        for k,name in enumerate(ROUTERS):
            result=onepair(r[mode][k],idx)
            if name in ('M','U') and result['n']:assert result['change']==0 and result['correct']==0
            out['pairs'].append(dict(**info,kind=mode,policy=name,**result))
            if mode=='live':vals[name]=result['correct']
        ids,left,right=idx;pf=r[mode+'_pf']
        q=pf[:,ids,left]-pf[:,ids,right]
        out['soft'].append(dict(**info,kind=mode,n=len(ids),mean0=avg(q[0]),mean1=avg(q[1]),positive_both=avg((q>0).all(0)),
            negative_both=avg((q<0).all(0)),absolute=avg(abs(q))))
    # P selects by sign of the evidence. W repeats the last operation after success if possible.
    w=np.where(o==l,o,d['op'][:,-1,None])
    pref=np.where(o==l,o,(delta<0).astype('i1'))
    for name,bits in zip(('O','H','P','W'),[o,l,pref,w]):
        result=onepair(np.stack([bits,bits]),pair)
        if n:assert result['correct']==int(name=='P')
        out['pairs'].append(dict(**info,kind='live',policy=name,**result))
    enough=n>=12 and info['covered']>=.1*len(delta)
    good=n>0 and vals['X']>.65 and vals['X']-vals['Z']>.05
    return dict(n=int(n),covered=info['covered'],X=vals['X'],Z=vals['Z'],meets=bool(good),status=state(enough,good))
def state(enough,good):
    return 'INSUFFICIENT' if not enough else ('PASS' if good else 'FAIL')
def natural(meta,z,p,shifts,out):
    v=z['game'][:,:,2,:2]
    op=np.where(v//4%2,v//2%2,v%2);win=v//8
    f=i=np.ones_like(op[:,0],dtype='i8')
    ids=np.arange(12*256).reshape(12,1,256)
    result=[]
    for j in range(11):
        if j in (6,10):
            info=dict(**meta,step=j+1)
            o=v[:,j]%2;l=v[:,j]//2%2
            key=p[:,j]*32+p[:,j-1]*16+(p[:,j-1]^op[:,j-1])*8+win[:,j-1]*4+o*2+l
            shadow=z['shadow'][:,(j-6)//4]
            assert np.array_equal(np.where(shifts[:,j],shadow[:,1],shadow[:,0]),op[:,j])
            eligible=(o!=l)&((f>=4*i)|(i>=4*f))
            usedF=usedI=0;total=right=opposite=removed=0;rates=[]
            for g in np.unique(key[eligible]):
                m=(key==g)&eligible
                left=m&(f>i);rightside=m&(i>f)
                a=np.broadcast_to(ids,left.shape)[left];b=np.broadcast_to(ids,left.shape)[rightside]
                valid=a[:,None]!=b[None,:];n=int(valid.sum())
                A=shadow.sum(1)[left];B=shadow.sum(1)[rightside]
                hit=int((valid&(A[:,None]==0)&(B[None,:]==2)).sum())
                rev=int((valid&(A[:,None]==2)&(B[None,:]==0)).sum())
                na=int(valid.any(1).sum());nb=int(valid.any(0).sum())
                out['groups'].append(dict(**info,key=int(g),nF=len(a),nI=len(b),usedF=na,usedI=nb,excluded=valid.size-n,
                    pairs=n,hit=hit,reverse=rev,rate=hit/n if n else ''))
                usedF+=na;usedI+=nb;total+=n;right+=hit;opposite+=rev;removed+=valid.size-n
                if n:rates.append(hit/n)
            ok=bool(total and right/total>.65 and avg(rates)>.65)
            enough=min(usedF,usedI)>=50 and len(rates)>=2
            row=dict(**info,eligible=int(eligible.sum()),usedF=usedF,usedI=usedI,groups=len(rates),pairs=total,
                excluded=removed,hits=right,reverse=opposite,weighted=right/total if total else '',equal_groups=avg(rates),
                meets=ok,status=state(enough,ok))
            out['natural'].append(row);result.append(row)
        f,i=update(f,i,op[:,j],win[:,j])
    return result
def free(meta,z,truths,out):
    vals={}
    for k,name in enumerate(POL):
        for j,w in enumerate(WORLDS):
            v=z['game'][:,:,k,j]
            ids=dict(**meta,policy=name,world=w)
            o=v%2;l=v//2%2;ch=v//4%2
            op=np.where(ch,l,o);hit=op==truths[:,:,j]
            r=2*(v//8)-1;dis=o!=l
            out['games'].append(dict(**ids,address=hit.mean(),late=hit[:,6:].mean(),reward=r.mean(),disagree=dis.sum(),
                H=(ch*dis).sum(),useH=avg(ch[dis]),both=((dis&(ch==1)).any(1)&(dis&(ch==0)).any(1)).mean()))
            vals[name,w]=hit.mean()
            for b,block in enumerate(BLOCKS50):
                out['blocks'].append(dict(**ids,block=block,hit=hit[b].sum(),reward=r[b].sum(),disagree=dis[b].sum(),H=ch[b][dis[b]].sum()))
            for t in range(12):
                out['curves'].append(dict(**ids,step=t+1,address=hit[:,t].mean(),reward=r[:,t].mean(),disagree=dis[:,t].sum(),H=ch[:,t][dis[:,t]].sum()))
    return vals
def combined(rs):
    if any(t['status']=='FAIL' for t in rs):return 'FAIL'
    if any(t['status']=='INSUFFICIENT' for t in rs):return 'INSUFFICIENT'
    return 'PASS'
def main():
    check();out=defaultdict(list)
    zs=[dataset(b) for b in BLOCKS50]
    truths=np.stack([truth(z) for z in zs])
    p=np.stack([z['p'] for z in zs])[:,:,None,:]
    sh=np.stack([z['shift'] for z in zs])[:,:,None,:]
    for a,s in itertools.product(ARMS,SEEDS):
        meta=dict(arm=a,seed=s)
        pr=[pairs(meta,a,s,K,out) for K in KS]
        z=read(f'free{a}{s}')
        nr=natural(meta,z,p,sh,out)
        vals=free(meta,z,truths,out)
        acc={k:(vals[k,'F']+vals[k,'I'])/2 for k in POL}
        gap=[vals['X',m]-vals['M',m] for m in 'FI']
        first=combined(pr);second=combined(nr)
        third=state(True,acc['X']-max(acc['M'],acc['U'])>.01 and min(gap)>=-.02)
        out['criteria'].append(dict(**meta,**{f'{k}{K}':v for K,r in zip(KS,pr) for k,v in r.items()},
          **{'acc_'+k:v for k,v in acc.items()},deltaF=gap[0],deltaI=gap[1],I=first,II=second,III=third,
          passed=first==second==third=='PASS'))
    for name,r in out.items():write(name,r)
    dec={}
    for a in ARMS:
        passed=[t['seed'] for t in out['criteria'] if t['arm']==a and t['passed']]
        dec[a]=dict(passed=passed,strong=len(passed)>=4)
    print(dec)
    with open('results/decision.json','x') as file:json.dump(dec,file,indent=2)
if __name__=='__main__':main()
