"""Chronological paired policies on fresh and historical tapes."""
from learn import *
METHODS=['Full','Clock','FullFirst','Preview30','Repeat30','None','At4','At7','At10','At13','At16','Rule','Timer']
# 0..24 are five replicate policies per method, 25..32 have no learned starts
NAMES=[(m,i) for m in METHODS for i in (SEEDS if m in METHODS[:5] else [0])]
N=len(NAMES)
def advisor():
    arr=np.zeros((N,96,5,512),'i1')
    for j in range(5):
        h=np.arange(512)
        with np.load(sibling(30)/'raw/weights.npz') as prev:old=prev['path'][1,:,-1]
        x=np.column_stack([MEM,F[j][:,[0,4,8,12,16]]/4])
        for i,z in enumerate(old):
            p=0;cur=x
            for width in [32,16,6]:
                k=cur.shape[1]*width
                cur=cur@z[p:p+k].reshape(-1,width)+z[p+k:p+k+width];p+=k+width
                if width!=6:cur=np.tanh(cur)
            arr[15+i,:,j]=cur.argmax(1)
    arr[20:25]=arr[15:20]
    for i,seed in enumerate(SEEDS):
        wf=unpack(read('Full'+str(seed))['path'][-1])
        wc=unpack(read('Clock'+str(seed))['path'][-1])
        x=np.zeros((96,18));x[:,0]=np.arange(1,97)/96
        arr[5+i]=forward(wc,x)[0].argmax(1)[:,None,None]
        for t in range(96):
            z=np.column_stack([np.full(2560,(t+1)/96),F.reshape(-1,17)/4])
            arr[i,t]=forward(wf,z)[0].argmax(1).reshape(5,512)
    arr[10:15]=arr[:5]
    arr[26:31]=np.arange(1,6)[:,None,None,None]
    arr[31]=(F[:,:,4:].max(2)<=0)*5
    return arr
def play(c,plus,coins,table):
    y,sig=tape(c,plus,coins)
    n=len(c);size=N*5*n
    m,b,r=np.indices((N,5,n),dtype='i2').reshape(3,-1)
    h=np.ones(size,'i2');age=h*0;run=h*0
    due=np.full(size,-1,'i2');paid=age.copy()
    order=np.full(size,-1,'i2');act=age.copy();special=order.copy()
    first=order.copy();dead=order.copy()
    mask=np.empty((size,96),bool)
    limited=(m>=10)&(m<20)
    for t in range(96):
        reg=F[b,h,age]>0
        offer=(age==4)&(run==4)&(MEM[h,-1]<0)&~reg
        yes=offer&(order<0)&(~limited|(first<0))&(m!=32)
        first[(first<0)&offer]=t
        ix=np.flatnonzero((dead<0)&offer)
        ix=ix[F[b[ix],h[ix],4:].max(1)<=0]
        dead[ix]=t
        sel=np.flatnonzero(yes)
        choice=table[m[sel],t,b[sel],h[sel]]
        go=sel[choice>0]
        order[go]=t;act[go]=choice[choice>0]
        due[go]=t+3*(act[go]-1)
        fire=(m==32)&(run>=16)&~reg&(order<0)
        order[fire]=t;act[fire]=6;due[fire]=t
        override=(due==t)&~reg
        buy=reg|override;due[buy]=-1
        special[override]=t
        mask[:,t]=buy
        paid+=y[r,t].astype('i2')*buy+3*override-3*(order==t)
        h,age=update(h,age,sig[r,t]*buy[:,None]);run=np.where(buy,0,run+1)
    return {k:z.reshape(N,5,n,-1) if z.ndim==2 else z.reshape(N,5,n)
       for k,z in dict(first=first,dead=dead,order=order,act=act,special=special,paid2=paid,bits=np.packbits(mask,axis=1)).items()}
def twins():
    out=[]
    for seed in SEEDS:
        w=unpack(read('Full'+str(seed))['path'][-1])
        for t in [8,32,48,64]:
            for h in [96,160,288,352]:
                for j in [0,*range(5,17)]:
                    v=F[0,h].copy()
                    if j:v[j]=.25
                    pred=forward(w,np.r_[t/96,v/4][None])[0][0]*128
                    out.append(dict(seed=seed,t=t,h=h,peak=j,action=pred.argmax(),**{'Q'+str(k):a for k,a in enumerate(pred)}))
    write('twins',out)
def generate(i):
    if i>=1601:return world(rng(i,10),256)
    r=np.random.default_rng([2026123030,i,13])
    return world(r,64)
if __name__=='__main__':
    check('LOCK.sha256');table=advisor();save('policy',actions=table)
    twins()
    for i in [*BLOCKS,*range(1501,1513)]:
        c,p,z=generate(i)
        l=play(c*0+100,p,z,table);r=play(c,p,z,table)
        save(str(i),c=c,plus=p,coins=z,**{k:np.stack([l[k],r[k]]) for k in l})
        print(i,2*N*5*len(c)*96,'decisions',flush=True)
