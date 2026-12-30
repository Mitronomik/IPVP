"""Diagnostic histories and free policies for D-invest-50."""
from train50 import *
from evaluate import truth,update
BLOCKS50=range(6001,6013)
POL=('O','H','X','Z','M','U','W','P')
ROUTERS=POL[2:6]
KS=(2,6)
def params(a,s):
    x,z=read(f'mix{a}{s}')['path'][-1]
    return dict(X=x,Z=z,M=read(f'mask{a}{s}')['path'][-1],U=x)
def decide(t,k,x,flip):
    q=gate(t[k],ordered(x,flip,k in ('U','M')))[0]
    return (q>.5).astype('i1')^flip,q
def templates(a,K):
    first=np.array([v for v in itertools.product((0,1),repeat=4) if sum(v)==2],dtype='i1')
    tail=np.array([sum(([j,1-j] for j in v),[]) for v in itertools.product((0,1),repeat=K//2)],dtype='i1')
    p=tape(500,6100+K,16)['p'][:5+K].T
    p=np.vstack([p,1-p]) if a=='Slot' else np.zeros((1,5+K),'i1')
    a1,a2,a3=np.indices((6,len(tail),len(p))).reshape(3,-1)
    op=np.column_stack([first[a1],tail[a2]])
    words=np.array(list(itertools.product((0,1),repeat=4)),dtype='i1')
    evidence=(1-2*op[:,:4])@words.T
    assert (np.sum(evidence>0,1)==5).all() and (np.sum(evidence<0,1)==5).all()
    return dict(op=op,word=words,p=p[a3],fold=a1.astype('i1'),delta=evidence)
def states(a,net,d):
    op,word,p=d['op'],d['word'],d['p']
    h=np.zeros((len(op)*16,12));prev=None
    for j in range(p.shape[1]):
        ptr=np.repeat(p[:,j],16)
        h,x,o,l=observe(net,a,ptr,prev,h)
        if j<op.shape[1]:
            win=np.tile(word[:,j],len(op)) if j<4 else np.ones(len(h),'i1')
            prev=ptr,np.repeat(op[:,j],16)^ptr,2*win-1
    assert (x[:,12:16].reshape(-1,16,4)==x[:,12:16].reshape(-1,16,4)[:,:1]).all()
    return h,x,o,l,ptr
def decode(h,d):
    fit=[]
    V=np.column_stack([np.ones(len(h)),h]);y=np.sign(d['delta'].ravel())
    groups=np.repeat(d['fold'],16)
    pred=np.full(len(y),np.nan)
    for k in range(6):
        use=(y!=0)&(groups!=k)
        A=V[use];pen=np.eye(13);pen[0,0]=0
        coef=np.linalg.solve(A.T@A+pen,A.T@y[use])
        fit.append(coef);pred[groups==k]=V[groups==k]@coef
    assert np.isfinite(pred).all()
    return np.stack(fit),pred.reshape(-1,16)
def probe(a,t,net,d):
    h,x,o,l,p=states(a,net,d)
    fit,pred=decode(h,d)
    data=dict(coef=fit,score=pred,o=o.reshape(-1,16),l=l.reshape(-1,16),
              inputs=x[:,12:].astype('i1').reshape(-1,16,6))
    # A separate intervention, replacing the two advice bits only.
    for prefix in ['live','fixed']:
        v=x.copy()
        O,L=o,l
        if prefix=='fixed':
            O=np.zeros_like(o);L=1-O
            v[:,16]=(2*p-1) if a=='Slot' else -1
            v[:,17]=-v[:,16]
        result=[];pf=[]
        for k in ROUTERS:
            choices=[]
            for flip in (0,1):
                ch,q=decide(t,k,v,flip)
                choices.append(np.where(ch,L,O).reshape(-1,16))
                if k=='X':
                    # P(F) for the action actually recommended in each displayed slot.
                    pf.append(((1-q)*((L if flip else O)==0)+q*((O if flip else L)==0)).reshape(-1,16))
            result.append(choices)
        data[prefix]=np.array(result)
        data[prefix+'_pf']=np.stack(pf)
    return data
def plays(a,net,t,z,rd):
    width=5*256;count=len(POL)
    h=np.zeros((count*width,12));prev=None
    f=i=np.ones(width,'i8')
    correct=truth(z);codes=[];shadow=[]
    for j,pp in enumerate(z['p']):
        p=np.tile(pp,count*5)
        h,x,o,l=observe(net,a,p,prev,h)
        o=o.reshape(count,width);l=l.reshape(count,width)
        c=np.zeros_like(o);c[1]=1
        for k in range(2,6):
            u=x[k*width:(k+1)*width]
            flip=np.tile(z['shift'][j],5)
            c[k]=decide(t,POL[k],u,flip)[0]
            if k==2 and j in [6,10]:
                assert np.array_equal(c[k][:512],decide(t,'X',u[:512],flip[:512])[0])
                # common-states counterfactual queries only, at actions 7 and 11
                shadow.append(np.stack([np.where(decide(t,'X',u[:512],m)[0],l[k,:512],o[k,:512]).reshape(2,256) for m in (0,1)]))
        if j:c[6]=(o[6]!=l[6])&(l[6]==desired)
        c[7]=(f!=i)&(o[7]!=l[7])&(l[7]==(f<i))
        op=np.where(c,l,o)
        win=((op==correct[j].ravel())|(np.tile(z['coin'][j],5)==1)).astype('i1')
        addr=op.ravel()^p
        chosen=rd[np.tile(z['ids'][j],5*count),np.tile(z['x'][j],5*count),np.tile(z['y'][j],5*count),addr]
        np.testing.assert_array_equal(chosen,np.where(addr,np.tile(z['y'][j],count*5),np.tile(z['x'][j],count*5)))
        prev=(p,addr,2*win.ravel()-1)
        desired=op[6]^(1-win[6])
        f,i=update(f,i,op[7],win[7])
        codes.append((o+2*l+4*c+8*win).reshape(count,5,256))
    return np.stack(codes),np.stack(shadow)
def dataset(b):
    return dict(**tape(500,b,256),shift=rng(501,b).integers(2,size=(12,256),dtype='i1'))
def main():
    check()
    for path in ('TRAIN.sha256','TEST.sha256'):
        for line in Path(path).read_text().splitlines():
            sha,name=line.split('  ');assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
    zs=[dataset(b) for b in BLOCKS50]
    for j in range(0,12,3):save(f'held{j}',**{k:np.stack([z[k] for z in zs[j:j+3]]) for k in zs[0]})
    for a in ARMS:
        designs={K:templates(a,K) for K in KS}
        for K in KS:save(f'templates{a}{K}',**designs[K])
        for s in SEEDS:
            net=operands(a,s);t=params(a,s);rd=read('readers')['id'+str(s)][0]
            for K in KS:save(f'pair{a}{s}_{K}',**probe(a,t,net,designs[K]))
            games,shadows=zip(*(plays(a,net,t,z,rd) for z in zs))
            save(f'free{a}{s}',game=np.stack(games),shadow=np.stack(shadows))
            print(a,s,'both probes and all games saved',flush=True)
if __name__=='__main__':main()
