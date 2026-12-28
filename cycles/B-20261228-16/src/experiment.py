"""Cycle 16. The old controller is frozen. Only observed losses train the new controller."""
from pathlib import Path
import numpy as np
from scipy.special import expit
import sys,hashlib,itertools,json,io,zipfile
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent/'B-20261228-15'
sys.path.insert(0,str(PARENT/'src'))
import apparatus as old
save,read,same,digest=old.save,old.read,old.same,old.digest
ARMS=['change','stable','repaired','blocked','greedy','fixed']
K=len(ARMS);B=96;N=2048;POST=1200
SD=.18;RATE=.18;PRICE=.02
def seeds(i):
    assert i in range(21)
    return (16100000+101*i if i<5 else 16200000+101*(i-5)),old.seed(i)
def parent(i):
    g,o=seeds(i)
    _,w=read(PARENT/f'artifacts/fit_{o}.zip')
    pol,fore=old.restore(o,w,'linked')
    cue=np.repeat(np.arange(3),6)
    cards=np.tile(np.array(list(itertools.permutations(range(3)))),(3,1))
    acts=pol.actions(cue[:,None],cards[:,None],np.ones(18))[0][:,0]
    assert (acts<3).all() and (cards[np.arange(18),acts]==w['key'][cue]).all()
    return fore,acts
def hidden(g):
    rng=np.random.default_rng(g+5)
    cut=int(rng.integers(240,321))
    axes=np.sort(rng.choice(6,3,replace=False))
    sign=int(2*rng.integers(2)-1)
    return cut,axes,sign
def old_result(fore,x,bias):
    z=-x+2*bias
    return fore.prob(np.column_stack((x,x+1,z,z-1)))
def norm(a):
    d=np.linalg.norm(a,axis=-1,keepdims=True)
    return a/np.maximum(d,1.e-12)
def response(u,axes,sign):
    return sign*3*np.sqrt(3)*np.prod(u[...,axes],axis=-1)
class Network:
    # First axis is a parallel world. No shared statistics, gradients or optimizer state.
    def __init__(self,rng,k,h,m,lr,prior=False):
        self.lr=lr
        def shared(a):return np.repeat(a[None,...],K,axis=0)
        self.p=dict(W=shared(rng.normal(0,np.sqrt(2/(k+h)),(k,h))),b=shared(np.zeros(h)),
              V=shared(np.zeros((h,m)) if prior else rng.normal(0,np.sqrt(1/h),(h,m))),
              v=shared(np.full(m,.25 if prior else 0.)))
        self.m={k:np.zeros_like(v) for k,v in self.p.items()}
        self.s={k:np.zeros_like(v) for k,v in self.p.items()}
        self.t=np.zeros(K,int)
    def forward(self,x):
        h=np.tanh(x@self.p['W']+self.p['b'][:,None,:])
        return h@self.p['V']+self.p['v'][:,None,:],(x,h)
    def back(self,cache,d):
        x,h=cache
        dz=(d@self.p['V'].swapaxes(1,2))*(1-h*h)
        self.g=dict(W=x.swapaxes(1,2)@dz,b=dz.sum(1),V=h.swapaxes(1,2)@d,v=d.sum(1))
    def update(self,live):
        self.t+=live
        lr=self.lr*np.sqrt(1-.999**np.maximum(1,self.t))/(1-.9**np.maximum(1,self.t))
        for k,r in self.g.items():
            shape=(K,)+(1,)*(r.ndim-1);mask=live.reshape(shape)
            self.m[k]=np.where(mask,.9*self.m[k]+.1*r,self.m[k])
            self.s[k]=np.where(mask,.999*self.s[k]+.001*r*r,self.s[k])
            self.p[k]-=mask*lr.reshape(shape)*self.m[k]/(np.sqrt(self.s[k])+1.e-8)
    def snapshot(self,out,prefix):
        for k,v in self.p.items():out[prefix+'/'+k]=v.copy()
def init(g):
    rng=np.random.default_rng(g+7)
    return dict(selector=Network(rng,3,12,1,.005,True),actor=Network(rng,2,12,6,.015),
                decoder=Network(rng,3,20,1,.008))
def snapshot(team,out,t):
    for name,obj in team.items():obj.snapshot(out,str(t)+'/'+name)
def restore(g,w,t='final'):
    team=init(g)
    for name,obj in team.items():
        for k in obj.p:obj.p[k]=w[str(t)+'/'+name+'/'+k].copy()
    return team
def eye(n):return np.broadcast_to(np.eye(n),(K,n,n))
def preferred(team):
    q,cache=team['selector'].forward(eye(3))
    return q[:,:,0],cache
def design(team):
    raw,cache=team['actor'].forward(eye(2))
    return norm(raw),raw,cache
def gradient_commands(centre,raw,noise,loss,use):
    # Score of the unnormalised Gaussian draw. Projection is part of the environment.
    n=use.sum(1)
    val=(loss-.25)*use/np.maximum(1,n[:,None])
    dy=np.einsum('kb,kbij->kij',val,noise)/SD
    return (dy-centre*(dy*centre).sum(-1,keepdims=True))/np.linalg.norm(raw,axis=2,keepdims=True)
def generator(rng):
    x=rng.uniform(-2,2,B);b=rng.integers(2,size=B);dark=rng.random(B)<.10
    bg=rng.normal(0,1.5,B);eps=rng.normal(0,.20,(B,2));eta=rng.normal(size=(B,2,6))
    coin=rng.random(B);option=rng.integers(3,size=B)
    return x,b,dark,bg,eps,eta,coin,option
def run_one(i):
    g,o=seeds(i);cut,axes,sign=hidden(g)
    fore,acts=parent(i);team=init(g);rng=np.random.default_rng(g+11)
    T=cut+POST
    w=dict(axes=axes,sign=np.array(sign),cut=np.array(cut),old_actions=acts)
    out=dict(command=np.empty((T,K,2,6),'f'),risk=np.empty((T,K,3)),pref=np.empty((T,K),'u1'),
             events=np.empty((T,B),'u1'),choice=np.empty((T,K,B),'u1'),pred=np.empty((T,K,B),'f2'),
             counts=np.empty((T,K,3),'u1'),sums=np.empty((T,K,3)),actual_loss=np.empty((T,K)),
             old_risk=np.empty((T,K)),ability=np.empty((T,K,2)))
    source=hashlib.sha256();access=hashlib.sha256()
    can_move=np.array([k in ('change','greedy','fixed') for k in ARMS])
    old_ok=np.array([k in ('stable','repaired') for k in ARMS])
    explore=np.array([0 if k=='greedy' else RATE for k in ARMS])
    for step in range(T):
        if step in [0,cut,cut+32,cut+128,cut+600]:snapshot(team,w,step)
        package=generator(rng);digest(source,*package)
        x,b,noise,bg,e,eta,coin,option=package
        after=step>=cut
        bias=np.broadcast_to(b,(K,B)).copy()
        if after:bias[2]=0
        d=bias^noise[None,:]
        p0=old_result(fore,x,b);bad=old_result(fore,x,np.zeros(B))
        previous=np.where((old_ok| (not after))[:,None],p0[None,:],bad[None,:])
        if after:
            previous[2]=bad
            assert np.array_equal(previous[0],previous[2])
        # Decisions precede observation of new data. No time, regime or hidden key is an input.
        q,sel_cache=preferred(team);pref=q.argmin(1)
        action=np.where(coin[None,:]<explore[:,None],option[None,:],pref[:,None])
        use=action==2;count=use.sum(1)
        centre,raw,actor_cache=design(team)
        u=norm(centre[:,None,:,:]+SD*eta[None,:,:,:])
        h=response(u,axes,sign)*(can_move&after)[:,None,None]
        pair=x[None,:,None]+bg[None,:,None]+bias[:,:,None]*h+e[None,:,:]
        data=np.concatenate((np.broadcast_to(x[None,:,None],(K,B,1)),pair),axis=2)*use[:,:,None]
        raw_p,cache=team['decoder'].forward(data);p=expit(raw_p[:,:,0])
        predicted=np.where(action==0,previous,np.where(use,p,.50))
        # Late observation is only used below; the true bias never enters the training update.
        loss=(predicted-d)**2
        paid=loss+PRICE*use
        masks=action[:,:,None]==np.arange(3)
        counts=masks.sum(1);sums=(masks*paid[:,:,None]).sum(1)
        err=(q-sums/np.maximum(1,counts))*(counts>0)/np.maximum(1,(counts>0).sum(1,keepdims=True))
        team['selector'].back(sel_cache,err[:,:,None])
        team['decoder'].back(cache,(((p-d)*use)/np.maximum(1,count[:,None]))[:,:,None])
        team['actor'].back(actor_cache,gradient_commands(centre,raw,eta[None,:,:,:].repeat(K,axis=0),loss,use))
        team['selector'].update(np.ones(K,bool))
        team['decoder'].update(count>0)
        team['actor'].update((count>0)&(np.arange(K)!=5))
        digest(access,action,previous*(action==0),data,predicted,d,paid)
        out['command'][step]=centre;out['risk'][step]=q;out['pref'][step]=pref
        out['events'][step]=b+2*noise+4*option+16*(coin<RATE)
        out['choice'][step]=action;out['pred'][step]=predicted
        out['counts'][step]=counts;out['sums'][step]=sums;out['actual_loss'][step]=paid.mean(1)
        out['old_risk'][step]=((previous-d)**2).mean(1)
        out['ability'][step]=response(centre,axes,sign)
        if step in (0,cut,cut+32,cut+128,cut+600,T-1):
            for lab,hh in [('selector',sel_cache[1]),('actor',actor_cache[1]),('decoder',cache[1]*use[:,:,None])]:
                w[f'hidden/{step}/{lab}']=hh.copy()
    snapshot(team,w,'final')
    for lab in ['W','b','V','v']:
        assert np.array_equal(w['0/actor/'+lab][5],w['final/actor/'+lab][5])
    for lab in ['command','risk','pref','choice','pred']:
        pre=out[lab][:cut]
        for j in [1,2,3]:assert np.array_equal(pre[:,0],pre[:,j])
    return dict(seed=g,parent_seed=o,cut=cut,stream=source.hexdigest(),visible=access.hexdigest(),
                arms=ARMS,batch=B,online=g+11,network=g+7,post=POST),{**w,**out}
