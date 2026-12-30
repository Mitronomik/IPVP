"""D47. Frozen recurrent core and two action regressions on observed payoffs."""
from core import *
import sys
TRAIN=range(3401,3465)
TEST=range(3601,3613)
LEARN=('hidden','logits','input','both','null')
POL=('native',*LEARN,'switch','bayes')
WORLDS=('F','I','noise','FI','IF')
def phi(w,x,h,y):
    d=w[4][:,0]-w[4][:,1]
    return (h,y[:,:2],x,np.c_[y[:,:2],x],h-((h@d)/(d@d))[:,None]*d)
def policy(w,theta,a,x,h,y,p):
    score=[y[:,0]-y[:,1]]
    for key,v in zip(LEARN,phi(w,x,h,y)):
        q=v@theta[key][1:]+theta[key][0]
        score.append(q[:,0]-q[:,1])
    gap=np.array(score)
    # Resolve exact physical ties before converting to operations.
    acts=(gap<0).astype('i1')
    if a=='Slot':
        acts^=p
        gap*=1-2*p
    assert np.isfinite(gap).all()
    return acts,gap
def verify():
    check()
    rd=read('readers')
    for s in SEEDS:
        idx=rd['id%d'%s];_,_,x,y,i=np.indices(idx.shape)
        np.testing.assert_array_equal(idx,np.where(i,y,x))
        np.testing.assert_array_equal(idx,rd['logits%d'%s][...,:3].argmax(-1))
    return rd
def fitted(a,s):
    w=restore(read('weights')[a+str(s)])
    u=read('fit'+a+str(s));theta={k:u[k] for k in LEARN}
    assert np.array_equal(u['new'][:612],flat(w)[:612])
    return w,theta
def sample(b):
    z=tape(47,b,256)
    op=rng(470,b).integers(2,size=(12,256),dtype='i1')
    truth=z['noise']>=np.where(z['regime']<.5,.9,.1)
    win=((op==truth)|(z['coin']==1)).astype('i1')
    return dict(**z,op=op,win=win)
def train():
    rd=verify();weights=read('weights')
    samples={b:sample(b) for b in TRAIN}
    for b in TRAIN[::8]:
        save(f'train{b}',**{k:np.stack([samples[j][k] for j in range(b,b+8)]) for k in samples[b]})
    for a,s in itertools.product(ARMS,SEEDS):
        w=restore(weights[a+str(s)])
        gram={};totals=[]
        for b,z in samples.items():
            n=256;h=np.zeros((n,12));prev=None;vec=[[] for _ in LEARN]
            action=z['op']^z['p'] if a=='Slot' else z['op']
            target=2*z['win'].ravel()-1
            for j,p in enumerate(z['p']):
                x=features(a,p,prev);h,y,_=step(w,x,h)
                for parts,v in zip(vec,phi(w,x,h,y)):parts.append(v)
                prev=(p,z['op'][j]^p,2*z['win'][j]-1)
            totals.append([np.sum(action==i) for i in [0,1]])
            for key,parts in zip(LEARN,vec):
                Z=np.column_stack([np.ones(target.size),np.concatenate(parts),target])
                value=np.stack([Z[action.ravel()==k].T@Z[action.ravel()==k] for k in [0,1]])
                if key not in gram:gram[key]=value
                else:gram[key]+=value
        data=dict(count=np.array(totals))
        for key in LEARN:
            S=gram[key];P=np.eye(S.shape[-1]-1);P[0,0]=0
            beta=np.stack([np.linalg.solve(t[:-1,:-1]+P,t[:-1,-1]) for t in S],1)
            assert np.isfinite(beta).all()
            data[key]=beta;data['gram_'+key]=S
        new=[u.copy() for u in w]
        new[4][:,:2]=data['hidden'][1:];new[5][:2]=data['hidden'][0]
        assert np.array_equal(new[4][:,2],w[4][:,2]) and new[5][2]==w[5][2]
        assert np.array_equal(flat(new)[:612],weights[a+str(s)][:612])
        save('fit'+a+str(s),**data,new=flat(new))
        print(a,s,'action counts',data['count'].sum(0),'frozen GRU and critic OK',flush=True)
def pointers(a,L):
    if a=='Rel':return np.zeros((12,1),dtype='i1')
    u=tape(47,3500+L,64)['p']
    return np.c_[u,1-u]
def odds(op,win):
    # prior integer odds F:I before each step. Arrays time x batch.
    n=op.shape[1];m=np.ones((len(op)+1,2,n),dtype='i8')
    for j in range(len(op)):
        lik=np.where(op[j],11,19)
        success=np.stack([lik,30-lik])
        m[j+1]=m[j]*np.where(win[j],success,20-success)
    return m
def diag(a,w,theta,L):
    pt=pointers(a,L)
    orders=np.array(list(itertools.product([0,1],repeat=L//2)),dtype='i1')
    n=len(orders)*pt.shape[1]
    p=np.tile(pt[:L+2],(1,len(orders)))
    u=np.repeat(orders.T,pt.shape[1],1)
    op=np.empty((L+1,n),dtype='i1')
    op[:L:2]=u;op[1:L:2]=1-u
    init=step(w,features(a,p[0]),np.zeros((n,12)))[1]
    B=init[:,:2].argmax(1).astype('i1')
    if a=='Slot':B^=p[0]
    op[-1]=B
    win=np.ones((L+1,3,n),dtype='i1')
    win[:L-2,0]=op[:L-2]!=B
    win[:L-2,1]=op[:L-2]==B
    h=np.zeros((n*3,12));prev=None;pred=[];gap=[];hx=[];xx=[]
    for j in range(L+2):
        ptr=np.tile(p[j],3);x=features(a,ptr,prev)
        h,y,_=step(w,x,h)
        actions,g=policy(w,theta,a,x,h,y,ptr)
        pred.append(actions.reshape(6,3,n));gap.append(g.reshape(6,3,n))
        if j>=L:
            hx.append(h.reshape(3,n,12));xx.append(x.reshape(3,n,4))
        if j<L+1:prev=(ptr,np.tile(op[j],3)^ptr,2*win[j].ravel()-1)
    pr=np.stack(pred);G=np.stack(gap)
    sel=(pr[L-2,0,0]!=B)&(pr[L,0]==B).all(0)
    assert (np.stack(xx)==np.stack(xx)[:,:1]).all()
    assert (pr[L:,3]==pr[L:,3,:1]).all()
    return dict(p=p,orders=u,B=B,op=op,win=win,pred=pr,gap=G,h=np.stack(hx),x=np.stack(xx),sel=sel)
def play(a,w,theta,z,reader):
    n=z['p'].shape[1]
    acc=np.full((12,5),.5)
    acc[:,0]=.9;acc[:,1]=.1;acc[:6,3:]=[.9,.1];acc[6:,3:]=[.1,.9]
    truth=(z['noise'][:,None,:]>=acc[:,:,None]).astype('i1')
    h=np.zeros((6*5*n,12));prev=None;codes=[]
    f=np.ones((5,n),'i8');i=f.copy()
    for j,p0 in enumerate(z['p']):
        p=np.tile(p0,30)
        x=features(a,p,prev);h,y,_=step(w,x,h)
        actions,g=policy(w,theta,a,x,h,y,p)
        act=actions.reshape(6,6,5,n)[np.arange(6),np.arange(6)]
        if j==0:
            B=act[0,0]
            assert (act[0]==B).all()
            ws=np.tile(B,(5,1))
        bayes=np.where(f==i,B,f<i).astype('i1')
        all_op=np.concatenate([act,ws[None],bayes[None]])
        addr=all_op^p0
        src=np.where(addr,z['y'][j],z['x'][j])
        for r in reader:np.testing.assert_array_equal(r[z['ids'][j],z['x'][j],z['y'][j],addr],src)
        wins=((all_op==truth[j])|(z['coin'][j]==1)).astype('i1')
        codes.append(all_op+2*wins+4*src)
        prev=(p,addr[:6].ravel(),2*wins[:6].ravel()-1)
        ws=ws^(1-wins[6])
        like=np.where(bayes,11,19)
        f*=np.where(wins[7],like,20-like);i*=np.where(wins[7],30-like,like-10)
    return np.stack(codes)
def run():
    rd=verify();nets={}
    for a,s in itertools.product(ARMS,SEEDS):
        w,theta=fitted(a,s);nets[a,s]=(w,theta)
        for L in (6,8):save(f'diag{a}{s}_{L}',**diag(a,w,theta,L))
        print(a,s,'paired exams saved',flush=True)
    for b in TEST:
        z=tape(47,b,256);data=dict(z)
        for a,s in nets:data[a+str(s)]=play(a,*nets[a,s],z,rd['id'+str(s)])
        save('test'+str(b),**data)
        print(b,'free games OK',flush=True)
if __name__=='__main__':{'train':train,'test':run}[sys.argv[1]]()
