"""One live decision per step. Shadow recommendations never enter feedback."""
from train49 import *
from evaluate import truth,update
BLOCKS49=range(5001,5013)
NAMES=('O','H','G0','G1','Gr','X0','X1','Xr','Yr','Zr','R','S','W','P')
ROUTER=('G','Y','X','Z')
def params(a,s):
    return dict(zip(ROUTER,np.concatenate([route(a,s),read(f'mix{a}{s}')['path'][-1]])))
def choose(t,x,shift):
    y=x.copy()
    if np.ndim(shift)==0:
        if shift:y[:,16:]=x[:,16:][:,::-1]
    else:
        take=shift==1;y[take,16:]=x[take,16:][:,::-1]
    p=gate(t,y)[0]
    return (p>.5).astype('i1')^shift,p
def randoms(b):
    return permute(491,b,256),permute(492,b,256),rng(493,b).random((12,256))<.5
def games(a,net,t,z,b,rd):
    flips,_,random=randoms(b)
    K=len(NAMES);width=5*256
    h=np.zeros((K*width,12));prev=None
    f=i=np.ones(width,'i8')
    sticky=np.zeros(width,'i1');correct=truth(z)
    codes=[];shadow=[]
    for j in range(12):
        p=np.tile(z['p'][j],K*5)
        h,x,o,l=observe(net,a,p,prev,h)
        o=o.reshape(K,width);l=l.reshape(K,width)
        c=np.zeros_like(o);c[1]=1
        for k in range(2,10):
            name,m=NAMES[k];u=x[k*width:(k+1)*width]
            flip=np.tile(flips[j],5) if m=='r' else int(m)
            c[k]=choose(t[name],u,flip)[0]
            if k==7:shadow.append(choose(t[name],u,1-flip)[0].reshape(5,256))
        c[10]=np.tile(random[j],5)
        c[11]=sticky
        if j:c[12]=(o[12]!=l[12])&(l[12]==desired)
        c[13]=(f!=i)&(o[13]!=l[13])&(l[13]==(f<i))
        op=np.where(c,l,o)
        win=((op==correct[j].ravel())|(np.tile(z['coin'][j],5)==1)).astype('i1')
        addr=op.ravel()^p
        chosen=rd[np.tile(z['ids'][j],5*K),np.tile(z['x'][j],5*K),np.tile(z['y'][j],5*K),addr]
        np.testing.assert_array_equal(chosen,np.where(addr,np.tile(z['y'][j],K*5),np.tile(z['x'][j],K*5)))
        prev=(p,addr,2*win.ravel()-1)
        sticky=c[11]^(1-win[11]);desired=op[12]^(1-win[12])
        f,i=update(f,i,op[13],win[13])
        codes.append((o+2*l+4*c+8*win).reshape(K,5,256))
    return np.stack(codes),np.stack(shadow)
def probe(a,net,t,z,b,code,forced):
    h=np.zeros((512,12));prev=None
    _,actions,_=randoms(b);correct=truth(z)
    rec=[];bits=[];error=[];keys=[]
    for j in range(12):
        p=np.tile(z['p'][j],2)
        h,x,o,l=observe(net,a,p,prev,h)
        choosebits=np.zeros(512,'u1')
        detail=[]
        for k,r in enumerate(ROUTER):
            q0,p0=choose(t[r],x,0);q1,p1=choose(t[r],x,1)
            choosebits|=((q0+2*q1).astype('u1')<<(2*k))
            diff=np.abs(p0+p1-1)
            detail.append([diff[(o!=l)&(x[:,15]==v)].sum() for v in [-1,0,1]])
        key=(((x[:,12:]+1).astype('i2'))@(3**np.arange(6))).astype('i2')
        op=np.tile(actions[j],2) if forced else o
        win=((op==correct[j,:2].ravel())|(np.tile(z['coin'][j],2)==1)).astype('i1')
        if not forced:np.testing.assert_array_equal(code[j,0,:2].ravel(),o+2*l+8*win)
        rec.append((o+2*l+4*op+8*win).reshape(2,256))
        bits.append(choosebits.reshape(2,256));error.append(detail);keys.append(key.reshape(2,256))
        prev=(p,op^p,win*2-1)
    return [np.stack(x) for x in (rec,bits,error,keys)]
def main():
    check()
    for line in Path('TRAIN.sha256').read_text().splitlines():
        sha,name=line.split('  ');assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
    zs=[tape(490,b,256) for b in BLOCKS49]
    for j in range(0,12,3):
        data={k:np.stack([z[k] for z in zs[j:j+3]]) for k in zs[0]}
        for k,name in enumerate(('shift','forced','random')):
            data[name]=np.stack([randoms(b)[k] for b in BLOCKS49[j:j+3]])
        save(f'held{j}',**data)
    for a,s in itertools.product(ARMS,SEEDS):
        net=operands(a,s);t=params(a,s);rd=read('readers')['id'+str(s)][0]
        exams=[]
        for b,z in zip(BLOCKS49,zs):
            game,shadow=games(a,net,t,z,b,rd)
            exams.append([game,shadow,*probe(a,net,t,z,b,game,True),*probe(a,net,t,z,b,game,False)])
        keys=('game','shadow','rec','bits','error','keys','old','oldbits','olderror','oldkeys')
        save(f'exam{a}{s}',**{k:np.stack(v) for k,v in zip(keys,zip(*exams),strict=True)})
        print(a,s,'all exams saved',flush=True)
if __name__=='__main__':main()
