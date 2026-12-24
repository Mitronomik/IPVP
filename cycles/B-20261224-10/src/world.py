"""Cross only the past. No current labels or reliability values enter the forward pass."""
from learn import *
TASKS=('old','opposite','images')
PASTS=('H','M','same_outcomes','clean','both','blank','no_y_H','no_y_M',
       'no_sign_H','no_sign_same','last_H','last_M','no_level_H','no_level_M')
def histories(g):
    rng=np.random.default_rng(g+21)
    # Pairs have the same sign and opposite confidence levels. Choose three
    # positive and three negative pairs for the six collisions. Protect the tail.
    order=rng.random((10,N)).argsort(0)
    signs=(order>=5).astype('uint8')
    mask=(order%5<3)
    tail=rng.integers(2,size=N,dtype='uint8')
    signs=np.vstack((signs,tail,1-tail))
    rnglevel=rng.integers(2,size=signs.shape,dtype='uint8')
    level=np.stack([rnglevel,1-rnglevel],axis=1).reshape(24,N)
    sign=signs.repeat(2,axis=0)
    clash=np.vstack([mask,np.zeros((2,N),bool)]).repeat(2,axis=0)
    code=sign+2*level
    yh=sign^(clash&(level==1))
    ym=sign^(clash&(level==0))
    alt=code^clash.astype('uint8')
    return dict(code=code,H=yh,M=ym,alt=alt,clean=sign,both=sign^clash)

def records(e,name,table):
    signless=name.startswith('no_sign')
    mode={'same_outcomes':'H','no_sign_same':'H'}.get(name,name.split('_')[-1])
    ids=e['alt'] if name in ('same_outcomes','no_sign_same') else e['code']
    truth=e.get(mode,e['H'])
    x=observation(table[ids,0],truth)
    if name.startswith('no_y'):x[:,:,2]=0
    if signless:
        x[:,:,0]=0
        # The two signed forecasts can differ slightly in magnitude. Remove this side channel.
        x[:,:,1]=encode(table[:,0])[:,1].reshape(2,2).mean(1)[ids//2]
    if name.startswith('no_level'):x[:,:,0]=np.sign(x[:,:,0])*.8;x[:,:,1]=0.
    if name.startswith('last'):x=x[-4:]
    if name=='blank':x=x[:0]
    return x

def questions(table,grid):
    return {'old':table[:,0],'opposite':table[:,1],'images':grid}

def decide(net,h,p):
    # Three evaluations of a single state: no reading, opposing evidence, agreeing evidence.
    a,b=h.shape[0],len(p)
    raw=np.broadcast_to(p[None,:,None],(a,b,3))
    sign=np.where(raw>.5,1.,-1.).astype(net.dtype)
    reading=sign*np.array([0,-1,1],net.dtype)
    hx=np.broadcast_to(h[:,None,None,:],(a,b,3,D))
    return expit(net.forward(hx,raw,reading)[2])

def simulate(i,net,table,grid):
    e=histories(seed(i));out={'past/'+k:v for k,v in e.items()}
    for name in PASTS:
        x=records(e,name,table)
        h=net.gru(x)[0]
        out[name+'/state']=h
        for task,p in questions(table,grid).items():
            pred=decide(net,h,p)
            out[name+'/'+task+'/p']=pred
            out[name+'/'+task+'/answer']=(pred>.5).astype('uint8')
    for a,b in [('no_y_H','no_y_M'),('no_sign_H','no_sign_same'),('last_H','last_M')]:
        for suffix in ['state']+[k+'/p' for k in TASKS]:
            assert np.array_equal(out[a+'/'+suffix],out[b+'/'+suffix])
    return out

if __name__=='__main__':
    i=int(sys.argv[1]);g=seed(i);root=Path(sys.argv[2])
    net,table,grid=load_fit(root/f'learn_{g}.zip',i)
    start=time.monotonic()
    out=simulate(i,net,table,grid)
    write(root/f'test_{g}.zip',dict(index=i,seed=g,env=g+21,groups=N,
          histories=list(PASTS),tasks=list(TASKS),evidence=['absent','conflict','agree'],
          seconds=time.monotonic()-start),out)
    print(g,'all counterfactuals saved',flush=True)
