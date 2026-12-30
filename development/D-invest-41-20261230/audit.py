"""Cross-check D41. No optimizer, action sampling or changes to decision rules."""
from model import np, SEEDS, BLOCKS, ARMS, read, rows, check, tape
from pathlib import Path
import json
check()
eq=np.testing.assert_array_equal
def close(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-10,rtol=0.)
def gru(w,x,h):
    z,r=np.split((np.tanh((np.c_[x,h]@w[0]+w[1])*.5)+1)*.5,2,axis=1)
    h=(1-z)*h+z*np.tanh(np.c_[x,r*h]@w[2]+w[3])
    return h,h@w[4]+w[5]
def unroll(a,s,p,prevslot,reward,case):
    w=weights[a,s];h=np.zeros((p.shape[1],12))
    for t,cur in enumerate(p):
        x=np.zeros((len(cur),4))
        x[:,0]=2*cur-1 if a=='Slot' else 1
        if t:
            x[:,1]=2*p[t-1]-1 if a=='Slot' else 1
            old=prevslot[t-1]
            x[:,2]=2*(old if a=='Slot' else old!=p[t-1])-1
            x[:,3]=reward[t-1]
            reset=(case==9)|(case==10)
            x[reset,1:]=0
            h[reset]=0
            x[case>=11,3]=1
        h,y=gru(w,x,h)
        yield y[:,:2]

cache=read('readers')
training={};weights={}
# Ordered orthogonal key pairs in both dictionaries
tags=2*((np.arange(16)[:,None]>>np.arange(3,-1,-1))&1)-1
tags=tags[tags.prod(1)>0]
pairs=tags[np.column_stack(np.where(tags@tags.T==0))]
vocab,i,j,k,l=np.indices((2,48,3,3,2)).reshape(5,-1)
K=pairs[i].copy()
K[vocab==1,:,0]*=-1
mem=np.eye(3)[np.c_[j,k]]
mem=np.concatenate((mem,1-mem),axis=-1)
for s in SEEDS:
    A,b,C,d,W=np.split(read('fitFreeCut%d'%s)['path'][-1],[510,595,935,939])
    att=np.exp(np.einsum('bi,ij,bkj->bk',K[np.arange(len(i)),l],W.reshape(4,4),K))
    att/=att.sum(1,keepdims=True)
    y=np.tanh(np.einsum('bi,bij->bj',att,mem)@A.reshape(6,85)+b)@C.reshape(85,4)+d
    close(y,cache['logits%d'%s].reshape(-1,4))
    close(att[np.arange(len(l)),l],cache['mass%d'%s].ravel())
    eq(y[:,:3].argmax(1),np.where(l,k,j))
    eq(y[:,:3].argmax(1),cache['id%d'%s].ravel())
    for a in ARMS:
        f=read('fit%s%d'%(a,s));training[a,s]=f
        assert f['path'].shape==(25,651) and f['selected'].shape==(480,12,128)
        assert np.isfinite(f['path']).all() and np.isfinite(f['stats']).all()
        shapes=[(16,24),(24,),(16,12),(12,),(12,3),(3,)]
        weights[a,s]=[u.reshape(sh) for u,sh in zip(np.split(f['path'][-1],[384,408,600,612,648]),shapes)]
    eq(training['Slot',s]['path'][0],training['Rel',s]['path'][0])
for j in range(480):
    z=tape(3,j+1,128)
    good=z['noise']<np.where(z['regime']<.75,.9,.1)
    for f in training.values():
        log=f['selected'][j];act=log%2;right=(act==z['p'])==good
        eq(log,act+2*np.where(act,z['y'],z['x'])+8*(~right&(z['coin']==0)))
        eq(f['stats'][j,-2:],[2*(log<8).mean()-1,right.mean()])
print('8640 D40 lookups, 10 training traces, 7372800 environment outcomes OK')
scenarios='H L H100 L100 noise HL LH sameH sameL H L H L'.split()
rates=np.array([[.9,.9],[.1,.1],[1,1],[0,0],[.5,.5],[.9,.1],[.1,.9]]+[[.9,.9],[.1,.1]]*3)
blocks={(r['arm'],int(r['seed']),int(r['block']),r['mode'],r['scenario']):r for r in rows('blocks')}
assert len(blocks)==2316
def inspect(a,s,log,pf):
    m=log.shape[1];act=log%2;f=act==p[:,:m]
    choice=np.where(act,Y[:,:m],X[:,:m])
    src=np.where(live[:,:m],Y[:,:m],X[:,:m])
    eq(log,act+2*choice+8*((choice!=src)&(z['coin'][:,None,:]==0)))
    for i in range(m):
        mode='own' if i<9 else ('reset' if i<=10 else 'positive')
        r=blocks[a,s,b,mode,scenarios[i]]
        close([float(r[k]) for k in ('first','address','source','success','follow','rule','p_follow')],
              [f[0,i].mean(),(act[8:,i]==live[8:,i]).mean(),(choice[8:,i]==src[8:,i]).mean(),
               (log[8:,i]<8).mean(),f[8:,i].mean(),(f[8:,i]==(rates[i,1]>=.5)).mean(),pf[8:,i].mean()])
maxdev=0.
for b in BLOCKS:
    z=read('base%d'%b)
    for k,x in tape(4,b,256).items():eq(z[k],x)
    p=np.repeat(z['p'][:,None,:],13,axis=1)
    X,Y=[np.repeat(z[n][:,None,:],13,axis=1) for n in ('x','y')]
    Y[:6,7:9]=X[:6,7:9]
    rate=np.repeat(rates.T,6,axis=0)[:,:,None]
    live=np.where(z['noise'][:,None,:]<rate,p,1-p)
    for ref in 'follow invert switch fixed bayes type oracle'.split():
        log=z[ref];act=log%2;ptr=p[:,:9];fail=log>=8
        inspect(ref,0,log,act==ptr)
        if ref=='switch':
            eq((act!=ptr)[0],False)
            eq((act!=ptr)[1:],np.cumsum(fail[:-1],axis=0)%2)
        elif ref=='bayes':
            llr=np.where(fail,-np.log(9),np.log(19/11))*np.where(act==ptr,1,-1)
            llr[:6,7:]=0
            od=np.log(3)+np.concatenate((llr[:1]*0,llr[:-1].cumsum(0)))
            close(z['posterior'],1/(1+np.exp(-od)))
            eq(act!=ptr,od<0)
        else:
            eq(act,dict(follow=ptr,invert=1-ptr,fixed=ptr*0,oracle=live[:,:9],
                        type=np.where(rate[:,:9]>=.5,ptr,1-ptr))[ref])
    for a in ARMS:
        d=read('paths%s%d'%(a,b))
        for s in SEEDS:
            log=d['code%d'%s];act=log%2
            pf=d['values%d'%s][d['idx%d'%s]]
            inspect(a,s,log,pf)
            for i,j,n in [(0,1,1),(7,8,7),(9,10,12),(11,12,12)]:
                eq(act[:n,i],act[:n,j]);eq(pf[:n,i],pf[:n,j])
            output=unroll(a,s,p.reshape(12,-1),act.reshape(12,-1),
                          np.where(log.reshape(12,-1)<8,1,-1),np.repeat(np.arange(13),256))
            y=np.stack(list(output)).reshape(12,13,256,2)
            eq(act,y.argmax(-1) if a=='Slot' else y.argmax(-1)^p)
            diff=(y[...,1]-y[...,0])*(2*p-1 if a=='Slot' else -1)
            alt=1/(1+np.exp(-diff))
            close(pf,alt)
            maxdev=max(maxdev,abs(pf-alt).max())
print('2316 test summaries, actions, posterior, indistinguishable histories OK. Max probability deviation',maxdev)
probes=read('probes')
bits=(np.arange(64)[:,None]>>np.arange(5,-1,-1))&1
eq(bits,probes['bits'])
inv,ip,ir,now=np.indices((2,64,64,2)).reshape(4,-1)
p=np.vstack((bits[ip].T,now))
for a,s in weights:
    out=list(unroll(a,s,p,p[:-1]^inv,2*bits[ir].T-1,np.zeros(len(inv))))[-1]
    close(out,probes[a+str(s)].reshape(-1,2))
    match=(out.argmax(1)==(now if a=='Slot' else 0)).reshape(2,64,64,2)
    for i in range(2):
        stay=match[i]==(i==0)
        pairs=[stay[:,j]&~stay[:,j-2**k] for j in range(64) if j.bit_count()==5 for k in range(1,6) if j>>k&1]
        assert len(pairs)==25
        r=next(r for r in rows('probes') if (r['arm'],int(r['seed']),int(r['forced_invert']))==(a,s,i))
        close([float(r[key]) for key in ['one','two','matched']],
              [stay[:,bits.sum(1)==5].mean(),(~stay[:,bits.sum(1)==4]).mean(),np.mean(pairs)])
decision=json.loads(Path('results/decision.json').read_text())
for a in ARMS:
    keep=set(SEEDS);ok=True
    for g in ['recovery','accumulation']:
        for row in rows('criteria'):
            if (a,g)!=(row['arm'],row['group']):continue
            th=float(row['threshold'])
            keep&={s for s in SEEDS if float(row[str(s)])>th}
            ok &= (float(row['mean'])>th and int(row['blocks'] or 12)>=10)
        assert decision[a][g]==dict(satisfied=ok and len(keep)>=4,intersection=sorted(keep))
print('All 163840 forced histories, matched-pair rates and joint decisions OK')
