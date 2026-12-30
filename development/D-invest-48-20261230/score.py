"""Registered reductions of saved D48 decisions."""
from evaluate import *
import json
def avg(x,m):
    return float(np.mean(x[m])) if m.any() else ''
def decode(c):
    o=c%2;l=c//2%2;g=c//4%2
    return o,l,g,np.where(g,l,o),c//8
def events(c):
    o=c%2;l=c//2%2;q=c//4%2;y=c//8%2
    op=c//16%2;win=c//32
    f=i=np.ones_like(op[:,0],dtype='i8')
    fs=[];ii=[]
    for j in range(12):
        fs.append(f);ii.append(i)
        f,i=update(f,i,op[:,j],win[:,j])
    return o,l,q,y,op,win,np.stack(fs,1),np.stack(ii,1)
def diag(meta,c,r):
    o,l,q,y,op,win,f,i=events(c)
    eligible=(o!=l)&((f>=4*i)|(i>=4*f))
    want=(l==(i>f))
    mode=np.arange(2)[None,None,:,None]
    right=(i>f)==mode
    out=[]
    for side in [0,1]:
        m=eligible&(want==side)
        t=dict(**meta,support='OH'[side],n=int(m.sum()),mislead=int((m&~right).sum()),
            G=avg(q==side,m),Y=avg(y==side,m),G_true=avg(q==side,m&right),G_false=avg(q==side,m&~right))
        r.append(t);out.append(t)
    return out
def release(meta,c,rows):
    o,l,q,y,op,win,f,i=events(c)
    B=o[:,0:1];oa=np.where(B,f,i);ob=np.where(B,i,f)
    assert np.array_equal(o,op) and np.array_equal(B[:,:,0],B[:,:,1])
    rv=(op[:,1:8]!=B)&(win[:,1:8]>0)&(o[:,2:9]==B)&(oa[:,2:9]>=9*ob[:,2:9])
    pt=(o[:,2:9]==B)&(ob[:,2:9]>=9*oa[:,2:9])&(win[:,2:9]>0)
    for event,m in [('revert',rv),('protect',pt)]:
        pick=m&(m.cumsum(1)==1)&(win[:,2:9]>0)
        for side in ['A','B']:
            bmode=B==np.arange(2)[None,None,:,None]
            mask=pick&(bmode if side=='B' else ~bmode)
            for name,a in zip('OHGY',[o,l,np.where(q,l,o),np.where(y,l,o)]):
                ch=a[:,3:10]!=B
                rows.append(dict(**meta,world=side,event=event,policy=name,n=int(mask.sum()),
                    chooseA=int((ch&mask).sum()),rateA=avg(ch,mask)))
def games(meta,c,truths,tot,blocks,curves):
    o,l,g,op,win=decode(c)
    assert (win<=1).all()
    hit=op==truths[:,:,None]
    vals={}
    for k,pol in enumerate(POL):
        for j,world in enumerate(WORLDS):
            ids=dict(**meta,policy=pol,world=world)
            z=hit[:,:,k,j];r=2*win[:,:,k,j]-1
            ch=g[:,:,k,j];dis=o[:,:,k,j]!=l[:,:,k,j];sw=ch[:,1:]!=ch[:,:-1]
            alt=sw&dis[:,1:]&dis[:,:-1]
            first=dis&(dis.cumsum(1)==1)
            useh=(dis&(ch==1)).any(1);useo=(dis&(ch==0)).any(1)
            tot.append(dict(**ids,address=z.mean(),late=z[:,6:].mean(),reward=r.mean(),disagree=dis.mean(),
                useH=avg(ch,dis),useH_first=avg(ch,first),useH_later=avg(ch,dis&~first),
                both_visited=(useh&useo).mean(),changes=sw.mean(),consecutive_switches=alt.sum()))
            vals[pol,world]=z.mean()
            for b,block in enumerate(TEST):
                blocks.append(dict(**ids,block=block,hit=z[b].sum(),reward=r[b].sum(),disagree=dis[b].sum(),useH=ch[b][dis[b]].sum()))
            for t in range(12):
                curves.append(dict(**ids,step=t+1,address=z[:,t].mean(),reward=r[:,t].mean(),
                    disagree=dis[:,t].mean(),useH=avg(ch[:,t],dis[:,t])))
    return vals
def decision(meta,d,v):
    I=False;bal=base=''
    if all(t['n']>0 for t in d):
        bal=np.mean([t['G'] for t in d]);base=np.mean([t['Y'] for t in d])
        I=bool(all(t['n']>=100 and t['G']>.65 for t in d) and bal-base>.05)
    acc={p:(v[p,'F']+v[p,'I'])/2 for p in POL}
    gain=acc['G']-max(acc[p] for p in 'OHRSWY')
    gap=[v['G',w]-max(v['O',w],v['H',w]) for w in 'FI']
    II=bool(gain>.01);III=bool(min(gap)>=-.02)
    return dict(**meta,nO=d[0]['n'],nH=d[1]['n'],chooseO=d[0]['G'],chooseH=d[1]['G'],balanced=bal,control=base,
                **{'acc_'+p:x for p,x in acc.items()},gain=gain,deltaF=gap[0],deltaI=gap[1],
                I=I,II=II,III=III,passed=I and II and III)
def main():
    check()
    D=[];R=[];T=[];B=[];C=[];A=[]
    truths=np.stack([truth(tape(480,b,256)) for b in TEST])
    for a,s in itertools.product(ARMS,SEEDS):
        meta=dict(arm=a,seed=s);z=read(f'exam{a}{s}')
        d=diag(meta,z['forced'],D);release(meta,z['native'],R)
        v=games(meta,z['game'],truths,T,B,C)
        A.append(decision(meta,d,v))
    for name,r in zip(('evidence','returns','games','blocks','curves','criteria'),(D,R,T,B,C,A)):write(name,r)
    dec={}
    for a in ARMS:
        passed=[t['seed'] for t in A if t['arm']==a and t['passed']]
        dec[a]=dict(passed=passed,strong=len(passed)>=4)
    print(dec)
    with open('results/decision.json','x') as out:json.dump(dec,out,indent=2)
if __name__=='__main__':main()
