"""18S. Fresh transfer tests and separately learned timing and priorities."""
from monitor import *
EXTRA=['split','split_reversed','split_pooled','split_cold','split_paced','legacy_paced']
ALL=MODES+EXTRA
WIDTH=19
def neural(p,feat):
    x=feat.reshape(len(p),-1,3)
    h=np.tanh(x@p[:,:9].reshape(-1,3,3)+p[:,None,9:12])
    return ((h@p[:,12:15,None]+x@p[:,15:18,None])[:,:,0]+p[:,18:]).reshape(feat.shape[:-1])
def split_run(p,h,price,cap,event,legacy=None):
    n=len(p);m=len(cap)
    record=legacy is not None
    expense=price.mean(1)-1
    paid_total=np.zeros((n,m),'i2')
    age=np.zeros((n,m,K),'i2');gap=np.zeros((n,m),'i2')
    stale=np.zeros_like(age,bool)
    total=np.zeros((n,m),'i2')
    hits=h.sum(axis=2,dtype=float);exposure=np.full_like(hits,4*HIST)
    when=np.empty((n,m,3));when[:,:,2]=expense
    which=np.empty((n,m,K,3));which[:,:,:,2]=np.log(price.astype(float))
    if record:
        assert n==6
        hits[3]=0;exposure[3]=0
        out={name:np.empty((n,m,T),'u1') for name in ['action','residual','corrected','spent']}
        last,smooth,best=observations(h[5],price)
        f=np.zeros((1,m,K,9));f[0,:,:,5]=.18*price
    for t in range(T):
        age+=1;gap+=1
        stale |= event[None,:,t,:]
        left=cap-paid_total
        when[:,:,0]=np.log1p(gap.astype(float))
        when[:,:,1]=np.log(np.maximum(1,left)/(T-t))
        inspect=neural(p[:,:WIDTH],when)>0
        which[:,:,:,0]=np.log1p(age.astype(float))
        which[:,:,:,1]=np.log1p(80*hits/np.maximum(exposure,1.))
        val=neural(p[:,WIDTH:],which)
        if record:
            inspect[-2:]=(paid_total[-2:]*T<(t+1)*cap)
            f[0,:,:,0]=6*(last-.22);f[0,:,:,1]=6*(smooth-.22);f[0,:,:,2]=6*(best-.22)
            f[0,:,:,3]=which[5,:,:,0]/4;f[0,:,:,6]=which[5,:,:,1]
            f[0,:,:,7]=3*np.minimum(1,left[5]/(T-t))[:,None];f[0,:,:,8]=(T-t)/T
            val[5]=-score(legacy[None],f)[0]
        val[price>left[:,:,None]]=-np.inf
        pick=np.where(inspect&(np.max(val,2)>-np.inf),val.argmax(2),K)
        choose=pick[:,:,None]==np.arange(K)
        found=(choose&stale).any(2)
        paid=(choose*price).sum(2,dtype='i2')
        paid_total+=paid
        assert np.all(paid_total<=cap)
        gap[inspect&(pick<K)]=0
        exposure+=age*choose
        hits+=found[:,:,None]*choose
        age[choose]=0;stale&=~choose
        loss=stale.sum(2)
        total+=loss
        if record:
            reading=.25+.02*paid[5]-.15*found[5]
            last=np.where(choose[5],reading[:,None],last)
            smooth=np.where(choose[5],(smooth+last)*.5,smooth)
            best=np.minimum(best,smooth)
            out['action'][:,:,t]=pick;out['spent'][:,:,t]=paid
            out['residual'][:,:,t]=loss;out['corrected'][:,:,t]=found
    if not record:return total
    out['remaining']=cap-paid_total;out['mistakes']=total
    return out
def fit_split(g):
    rng=np.random.default_rng(g+7)
    centre=np.zeros(2*WIDTH);sd=np.full_like(centre,.4)
    draws=[];losses=[];mean=[]
    for j in range(GEN):
        pop=rng.normal(centre,sd,(POP,2*WIDTH));pop[0]=centre
        h,price,cap,event=practice_worlds(rng)
        loss=split_run(pop,np.broadcast_to(h,(POP,*h.shape)),price,cap,event)
        elite=pop[loss.sum(1).argsort(kind='stable')[:ELITE]]
        centre=.25*centre+.75*elite.mean(0)
        sd=np.maximum(.035,.35*sd+.65*elite.std(axis=0))
        draws.append(pop);losses.append(loss);mean.append(centre.copy())
    return dict(candidates=np.array(draws),practice=np.array(losses),centres=np.array(mean),policy=centre)
def path2(i):return ROOT/f"artifacts/split_{POOL[i]['seed']}.zip"
def execute2(i,mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    file=path2(i);info=POOL[i];g=info['seed']+500000
    if mode=='fit':assert not file.exists()
    init=expand(parent(i));meta,prior=read(path(i))
    assert np.array_equal(prior['initial'],init)
    base=evaluate(g,init,prior['policy'])
    fit=fit_split(g)
    n=len(EXTRA);c=len(CONDITIONS);p=np.repeat(fit['policy'][None],n,0)
    h=base['history'];rank=base['rank']
    mate=np.take_along_axis(rank.argsort(1),3-rank,axis=1)
    inp=np.broadcast_to(h,(n,c,N,HIST,K)).astype(float)
    inp[1]=np.take_along_axis(h,mate[:,None,:],axis=2)
    inp[2]=h.mean(2,keepdims=True)
    data=split_run(p,inp.reshape(n,c*N,HIST,K),base['prices'].reshape(-1,K),base['limit'].ravel(),
                  base['change'].reshape(c*N,T,K),prior['policy'])
    for k,a in data.items():base[k]=np.concatenate((base[k],a.reshape(n,c,N,*a.shape[2:])))
    for k in ['action','residual','spent','corrected']:
        assert np.array_equal(base[k][:,0,:,:48],base[k][:,-1,:,:48])
    for key in ('split_reversed','split_pooled','split_cold'):
        for ci in [0,1,2,5]:
            assert np.array_equal(base['spent'][ALL.index(key),ci],base['spent'][ALL.index('split'),ci])
    description=dict(**meta,modes=ALL,fit=g+7,exam=g+11,base_sha256=hashlib.sha256(path(i).read_bytes()).hexdigest())
    arrays=dict(initial=np.zeros(2*WIDTH),legacy=prior['policy'],**base,**fit)
    if mode=='fit':save(file,description,arrays)
    m,obs=read(file);assert m==description;same(arrays,obs)
    print(i,info['seed'],mode,'OK',hashlib.sha256(fit['policy'].tobytes()).hexdigest(),
          hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':execute2(int(sys.argv[1]),sys.argv[2])
