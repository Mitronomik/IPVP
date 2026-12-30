"""D46. No update of any controller weight. F=0, I=1. Use 1 for a positive outcome."""
from core import *
BLOCKS=range(3201,3213)
VAR=('A','B','N','A_nullB','B_nullA','A_axisB','B_axisA','A_fullB','B_fullA')
PROBES=('hidden','null','logit','input','inert')
def bits(n):
    return ((np.arange(2**n)[:,None]>>np.arange(n-1,-1,-1))&1).astype('i1')
def output(a,w,h,p):
    d=w[4][:,0]-w[4][:,1]
    gap=h@d+(w[5][0]-w[5][1])
    if a=='Slot':gap*=1-2*p
    return gap
def act(a,w,h,p):
    y=h@w[4]+w[5];v=y[:,:2].argmax(-1).astype('i1')
    if a=='Slot':v^=p
    g=output(a,w,h,p)
    assert np.isfinite(g).all() and np.array_equal(v,g<0)
    return g,v
def compact(v):
    x,i=np.unique(v,return_inverse=True)
    i=i.reshape(v.shape).astype('u2' if len(x)<=65536 else 'u4')
    assert np.array_equal(x[i],v)
    return x,i
def play(a,w,z,reader=None):
    if reader is None:
        p=np.zeros((12,2048),'i1');wins=bits(11).T
    else:
        p=np.tile(z['p'],(1,3))
        live=(z['noise'][:,None,:]>=np.array([.9,.1,.5])[None,:,None]).reshape(p.shape).astype('i1')
    h=np.zeros((p.shape[1],12));prev=None;ops=[];gaps=[];rs=[]
    for j in range(12):
        h=step(w,features(a,p[j],prev),h)[0]
        g,op=act(a,w,h,p[j]);ops.append(op);gaps.append(g)
        if reader is None:
            if j==11:break
            win=wins[j]
        else:
            slot=p[j]^op
            ids,x,y,coin=[np.tile(z[key][j],3) for key in ('ids','x','y','coin')]
            src=np.where(slot,y,x)
            for rd in reader:np.testing.assert_array_equal(rd[ids,x,y,slot],src)
            win=((op==live[j])|(coin==1)).astype('i1')
        rs.append(win);prev=(p[j],p[j]^op,win*2-1)
    if reader is None:return dict(op=np.array(ops),win=np.array(rs),gap=np.array(gaps))
    shape=(12,3,-1)
    gx,gi=compact(np.array(gaps).reshape(shape))
    op=np.array(ops).reshape(shape)
    assert (op[0]==op[0,0]).all()
    return dict(code=op+2*np.array(rs).reshape(shape),gx=gx,gi=gi)
def settings(a):
    cols=[]
    for group in range(2):
        if a=='Slot':
            t=tape(46,3301+group,32)['p']
            ptr=np.c_[t,1-t]
        else:ptr=np.zeros((12,1),'i1')
        for q in bits(3):
            if (q[0]==q[1])==group:
                cols.append((ptr,np.repeat(q[:,None],ptr.shape[1],1),np.full(ptr.shape[1],group,'i1')))
    return tuple(np.concatenate(v,axis=-1) for v in zip(*cols))
def prepare(a,w):
    p,orders,group=settings(a)
    n=len(group)
    op=(np.repeat(orders,2,axis=0)^np.arange(6,dtype='i1')[:,None]%2)
    B=act(a,w,step(w,features(a,p[0]),np.zeros((n,12)))[0],p[0])[1]
    win=np.ones((6,3,n),'i1')
    win[:4,0]=op[:4]!=B
    win[:4,1]=op[:4]==B
    prev=None;h=np.zeros((3*n,12));states=[];gaps=[];inputs=[];choices=[]
    for j in range(7):
        pt=np.tile(p[j],3)
        x=features(a,pt,prev);h=step(w,x,h)[0]
        g,v=act(a,w,h,pt)
        inputs.append(x.reshape(3,n,4));states.append(h.reshape(3,n,12));gaps.append(g.reshape(3,n));choices.append(v.reshape(3,n))
        if j<6:prev=(pt,pt^np.tile(op[j],3),2*win[j].ravel()-1)
    inputs=np.stack(inputs);choices=np.stack(choices)
    assert np.array_equal(choices[0,0],B)
    assert (inputs[5:]==inputs[5:,:1]).all()
    elig=(choices[4,0]!=B)&(choices[6]==B).all(0)
    return dict(p=p,orders=orders,group=group,B=B,op=op,win=win,H=np.stack(states),X=inputs,
                choices=choices,gap=np.stack(gaps),eligible=elig)
def split(w,h):
    d=w[4][:,0]-w[4][:,1]
    assert d@d>0
    axis=((h@d)/(d@d))[...,None]*d
    return h-axis,axis
def probe(w,z):
    n=len(z['B']);Y=np.stack([2*z['B']-1,1-2*z['B']]).astype(float)
    ret=dict(label=Y)
    for j in [4,6]:
        h=z['H'][j,:2];null,_=split(w,h)
        raw=h@w[4]+w[5]
        for name,x in zip(PROBES,[h,null,(raw[...,0]-raw[...,1])[...,None],z['X'][j,:2],Y[...,None]]):
            predictions=np.empty((2,n));coeff=[]
            for g in (0,1):
                test=z['group']==g
                train=x[:,~test].reshape(-1,x.shape[-1]);label=Y[:,~test].ravel()
                xm=train.mean(0);ym=label.mean();center=train-xm
                beta=np.linalg.solve(center.T@center+1e-6*np.eye(len(xm)),center.T@(label-ym))
                intercept=ym-xm@beta
                predictions[:,test]=x[:,test]@beta+intercept
                coeff.append(np.r_[intercept,beta])
            ret[name+str(j+1)]=predictions
            ret['coef'+name+str(j+1)]=np.stack(coeff)
    return ret
def tree(a,w,z):
    p=z['p'];n=len(z['B']);h=z['H'][6]
    null,axis=split(w,h)
    hybrids=np.stack([*h,null[1]+axis[0],null[0]+axis[1],null[0]+axis[1],null[1]+axis[0],h[1],h[0]])
    # A_nullB and B_axisA are the same hybrid, as are B_nullA and A_axisB.
    m=len(VAR);gaps=[]
    h=hybrids[:,None,:,:]
    for j in range(6):
        pt=np.tile(p[6+j],m*2**j)
        g,o=act(a,w,h.reshape(-1,12),pt)
        gaps.append(g.reshape(m,2**j,n))
        if j==5:break
        ot=np.repeat(o.reshape(m,2**j,n),2,axis=1).ravel()
        ht=np.repeat(h,2,axis=1).reshape(-1,12)
        rew=np.tile(np.repeat([-1,1],n),m*2**j)
        old=np.tile(p[6+j],m*2**(j+1));cur=np.tile(p[7+j],m*2**(j+1))
        x=features(a,cur,(old,old^ot,rew))
        h=step(w,x,ht)[0].reshape(m,2**(j+1),n,12)
    G=np.concatenate(gaps,axis=1)
    np.testing.assert_array_equal(G[[7,8,5,6]],G[[1,0,4,3]])
    delta=G[3:5,0]-G[:2,0]
    assert abs(delta).max()<1e-11 and np.array_equal(G[3:5,0]<0,G[:2,0]<0)
    np.testing.assert_allclose(G[:3,0],z['gap'][6],rtol=0,atol=1e-11)
    # Store only unique trajectories. Columns 5..8 above are exact aliases.
    return dict(states=hybrids,tree=G[:5],index=np.array([0,1,2,3,4,4,3,1,0]),error=delta)
def main():
    check();weights=read('weights');rd=read('readers')
    for s in SEEDS:
        idx=rd['id%d'%s];_,_,x,y,i=np.indices(idx.shape)
        np.testing.assert_array_equal(idx,np.where(i,y,x))
        np.testing.assert_array_equal(idx,rd['logits%d'%s][...,:3].argmax(-1))
    nets={(a,s):restore(weights[a+str(s)]) for a,s in itertools.product(ARMS,SEEDS)}
    for (a,s),w in nets.items():
        z=prepare(a,w)
        save(f'state{a}{s}',**z,**probe(w,z))
        save(f'paths{a}{s}',**tree(a,w,z))
        if a=='Rel':save('exact'+str(s),**play(a,w,None))
        print(a,s,'prefixes, probe and continuations retained',flush=True)
    for b in BLOCKS:
        z=tape(46,b,256)
        save('tape'+str(b),**z)
        for a in ARMS:
            records={}
            for s in SEEDS:
                for k,v in play(a,nets[a,s],z,rd['id'+str(s)]).items():records[k+str(s)]=v
            save(a+str(b),**records)
        print(b,'natural branches and readers OK',flush=True)
if __name__=='__main__':main()
