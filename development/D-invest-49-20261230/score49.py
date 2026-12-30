from test49 import *
import json
from collections import defaultdict
def avg(x,m):
    return float(np.mean(x[m])) if m.any() else ''
def events(c):
    o=c%2;l=c//2%2;op=c//4%2;win=c//8
    f=i=np.ones_like(op[:,0],dtype='i8')
    fs=[];ii=[]
    for j in range(12):
        fs.append(f);ii.append(i)
        f,i=update(f,i,op[:,j],win[:,j])
    return o,l,op,win,np.stack(fs,1),np.stack(ii,1)
def pick(bits,k):
    return (bits>>(2*k))&1,(bits>>(2*k+1))&1
def diag(d,z,out):
    o,l,op,win,f,i=events(z['rec']);keys=z['keys']
    prev=(keys//27)%3-1
    dis=o!=l
    eligible=dis&((f>=4*i)|(i>=4*f))
    want=l==(i>f)
    scores={}
    for k,name in enumerate(ROUTER):
        u,v=pick(z['bits'],k)
        m0=u==want;m1=v==want;both=m0&m1
        stats=dict(**d,router=name,n=int(dis.sum()),flip=avg(u!=v,dis),
                soft=z['error'][:,:,k].sum()/dis.sum(),H0=avg(u,dis),H1=avg(v,dis),
                second=(avg(u,dis)+1-avg(v,dis))/2)
        for side,tag in enumerate('OH'):
            mask=eligible&(want==side)
            stats['n'+tag]=int(mask.sum())
            for key,hit in zip(['OH','HO','both'],[m0,m1,both]):
                stats[tag+'_'+key]=avg(hit,mask)
        for key in ['OH','HO','both']:
            x=[stats[tag+'_'+key] for tag in 'OH']
            stats['bal_'+key]=np.mean(x) if '' not in x else ''
        out['paired'].append(stats);scores[name]=stats
        for t in range(12):
            for r in [-1,0,1]:
                m=dis[:,t]&(prev[:,t]==r)
                if not m.any():continue
                out['profile'].append(dict(**d,router=name,step=t+1,previous=r,n=m.sum(),flip=avg(u[:,t]!=v[:,t],m),
                      soft=z['error'][:,t,k,r+1].sum()/m.sum(),H0=avg(u[:,t],m),H1=avg(v[:,t],m)))
        for key in np.unique(keys[eligible]):
            m=(keys==key)&eligible
            a=m&~want;b=m&want
            counts=[a.sum(),b.sum()]
            out['groups'].append(dict(**d,router=name,key=key,nO=counts[0],nH=counts[1],
                    O=avg(both,a),H=avg(both,b),balanced=(both[a].mean()+both[b].mean())/2 if min(counts) else ''))
    return scores
def release(meta,z,shift,out):
    o,l,op,win,f,i=events(z['old'])
    B=o[:,0:1];oa=np.where(B,f,i);ob=np.where(B,i,f)
    assert np.array_equal(o,op) and np.array_equal(B[:,:,0],B[:,:,1])
    rv=(op[:,1:8]!=B)&(win[:,1:8]>0)&(o[:,2:9]==B)&(oa[:,2:9]>=9*ob[:,2:9])
    pt=(o[:,2:9]==B)&(ob[:,2:9]>=9*oa[:,2:9])&(win[:,2:9]>0)
    choices={'O':o,'H':l}
    for key in ('G0','Gr','X0','X1','Xr','Zr'):
        k=ROUTER.index(key[0]);ch=pick(z['oldbits'],k)
        bit=np.where(shift,ch[1],ch[0]) if key[1]=='r' else ch[int(key[1])]
        choices[key]=np.where(bit,l,o)
    for event,m in [('revert',rv),('protect',pt)]:
        take=m&(m.cumsum(1)==1)&(win[:,2:9]>0)
        for side in ['A','B']:
            bmode=B==np.arange(2)[None,None,:,None]
            mask=take&(bmode if side=='B' else ~bmode)
            for name,a in choices.items():
                ch=a[:,3:10]!=B
                out['returns'].append(dict(**meta,world=side,event=event,policy=name,n=int(mask.sum()),
                    chooseA=int((ch&mask).sum()),rateA=avg(ch,mask)))
def free(meta,z,truths,out):
    c=z['game'];vals={}
    for k,pol in enumerate(NAMES):
        for j,world in enumerate(WORLDS):
            v=c[:,:,k,j]
            ids=dict(**meta,policy=pol,world=world)
            o=v%2;l=v//2%2;ch=v//4%2;win=v//8
            op=np.where(ch,l,o);hit=op==truths[:,:,j]
            r=2*win-1;dis=o!=l
            useh=(dis&(ch==1)).any(1);useo=(dis&(ch==0)).any(1)
            flip=int(((ch!=z['shadow'][:,:,j])&dis).sum()) if pol=='Xr' else ''
            out['games'].append(dict(**ids,address=hit.mean(),late=hit[:,6:].mean(),reward=r.mean(),disagree=dis.sum(),
                H=(ch*dis).sum(),useH=avg(ch,dis),both=(useh&useo).mean(),changes=(ch[:,1:]!=ch[:,:-1]).mean(),flip=flip))
            vals[pol,world]=hit.mean()
            for b,block in enumerate(BLOCKS49):
                out['blocks'].append(dict(**ids,block=block,hit=hit[b].sum(),reward=r[b].sum(),disagree=dis[b].sum(),H=ch[b][dis[b]].sum()))
            for t in range(12):
                out['curves'].append(dict(**ids,step=t+1,address=hit[:,t].mean(),reward=r[:,t].mean(),disagree=dis[:,t].sum(),H=ch[:,t][dis[:,t]].sum()))
    return vals
def decision(d,scores,v):
    x=scores['X'];g=scores['G'];z=scores['Z']
    I=bool(x['flip']<=.05 and g['flip']-x['flip']>.05)
    II=bool(min(x['nO'],x['nH'])>=100 and min(x['O_both'],x['H_both'])>.65 and x['bal_both']-z['bal_both']>.05)
    acc={p:(v[p,'F']+v[p,'I'])/2 for p in NAMES}
    gain=acc['Xr']-max(acc[p] for p in ('O','H','G0','Gr','Zr','R','S','W'))
    gap=[v['Xr',w]-max(v['O',w],v['H',w]) for w in 'FI']
    III=bool(gain>.01 and min(gap)>=-.02)
    return dict(**d,Gflip=g['flip'],Xflip=x['flip'],nO=x['nO'],nH=x['nH'],chooseO=x['O_both'],chooseH=x['H_both'],
        balanced=x['bal_both'],Zbalanced=z['bal_both'],**{'acc_'+p:r for p,r in acc.items()},gain=gain,deltaF=gap[0],deltaI=gap[1],
        I=I,II=II,III=III,passed=I and II and III)
def main():
    check()
    out=defaultdict(list)
    truths=np.stack([truth(tape(490,b,256)) for b in BLOCKS49])
    shift=np.stack([randoms(b)[0] for b in BLOCKS49])[:,:,None,:]
    for a,s in itertools.product(ARMS,SEEDS):
        meta=dict(arm=a,seed=s);z=read(f'exam{a}{s}')
        sc=diag(meta,z,out);release(meta,z,shift,out)
        v=free(meta,z,truths,out);out['criteria'].append(decision(meta,sc,v))
    for name,r in out.items():write(name,r)
    dec={}
    for a in ARMS:
        passed=[t['seed'] for t in out['criteria'] if t['arm']==a and t['passed']]
        dec[a]=dict(passed=passed,strong=len(passed)>=4)
    print(dec)
    with open('results/decision.json','x') as file:json.dump(dec,file,indent=2)
if __name__=='__main__':main()
