from model import *
def recommend(net,g,a,p,prev,h):
    h,x,o,l=observe(net,a,p,prev,h)
    return h,o,l,np.stack([gate(t,x)[0]>.5 for t in g]).astype('i1')
def update(f,i,op,win):
    k=np.where(op,11,19)
    return f*np.where(win,k,20-k),i*np.where(win,30-k,k-10)
def truth(z):
    rate=np.array([[.9,.1,.5,.9,.1]]*6+[[.9,.1,.5,.1,.9]]*6)
    return (z['noise'][:,None,:]>=rate[:,:,None]).astype('i1')
def free(net,g,a,z,b,rd):
    n=len(z['regime']);width=5*n;alln=8*width
    h=np.zeros((alln,12));prev=None
    flip=np.zeros(width,'i1');f=np.ones(width,'i8');i=f.copy()
    rand=rng(483,b).random((12,n))
    yt=truth(z)
    codes=[]
    for j in range(12):
        p=np.tile(z['p'][j],40)
        h,x,o,l=observe(net,a,p,prev,h)
        o=o.reshape(8,width);l=l.reshape(8,width)
        choice=np.zeros_like(o);choice[1]=1
        for k in [2,3]:
            choice[k]=gate(g[k-2],x[k*width:(k+1)*width])[0]>.5
        choice[4]=np.tile(rand[j]<.5,5)
        choice[5]=flip
        if j:choice[6]=(l[6]==desired)&(l[6]!=o[6])
        choice[7]=(l[7]==(f<i))&(f!=i)&(l[7]!=o[7])
        op=np.where(choice,l,o)
        win=((op==yt[j].ravel())|(np.tile(z['coin'][j],5)==1)).astype('i1')
        addr=op.ravel()^p
        chosen=rd[np.tile(z['ids'][j],40),np.tile(z['x'][j],40),np.tile(z['y'][j],40),addr]
        np.testing.assert_array_equal(chosen,np.where(addr,np.tile(z['y'][j],40),np.tile(z['x'][j],40)))
        prev=(p,addr,2*win.ravel()-1)
        flip=choice[5]^(1-win[5]);desired=op[6]^(1-win[6])
        f,i=update(f,i,op[7],win[7])
        codes.append((o+2*l+4*choice+8*win).reshape(8,5,n))
    return np.stack(codes)
def common(net,g,a,z,b,code,forced):
    h=np.zeros((512,12));prev=None;out=[]
    ops=rng(484,b).integers(2,size=(12,256),dtype='i1')
    y=truth(z)[:,:2].reshape(12,512)
    for j,pp in enumerate(z['p']):
        p=np.tile(pp,2)
        h,o,l,gatebits=recommend(net,g,a,p,prev,h)
        op=np.tile(ops[j],2) if forced else o
        win=((op==y[j])|(np.tile(z['coin'][j],2)==1)).astype('i1')
        if not forced:
            k=code[j,0,:2].ravel()
            np.testing.assert_array_equal(k,o+2*l+8*win)
        out.append((o+2*l+4*gatebits[0]+8*gatebits[1]+16*op+32*win).reshape(2,256))
        prev=(p,op^p,2*win-1)
    return np.stack(out)
def evaluate():
    check()
    for line in Path('TRAIN.sha256').read_text().splitlines():
        sha,name=line.split('  ');assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
    zs=[tape(480,b,256) for b in TEST]
    for start in range(0,12,3):
        save(f'tapes{start}',**{k:np.stack([z[k] for z in zs[start:start+3]]) for k in zs[0]})
    for a,s in itertools.product(ARMS,SEEDS):
        net=operands(a,s);g=route(a,s)
        rd=read('readers')['id'+str(s)]
        assert (rd==rd[:1]).all()
        games=[];pairs=[];old=[]
        for b,z in zip(TEST,zs):
            c=free(net,g,a,z,b,rd[0])
            games.append(c)
            pairs.append(common(net,g,a,z,b,c,True))
            old.append(common(net,g,a,z,b,c,False))
        save(f'exam{a}{s}',game=np.stack(games),forced=np.stack(pairs),native=np.stack(old))
        print(a,s,'12 blocks done',flush=True)
if __name__=='__main__':evaluate()
