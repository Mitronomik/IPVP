"""New worlds, one optional measurement in each episode. No weight updates."""
from mind import *
import io,zipfile,json
W=256
PANEL=512
A=6
T=16
METHODS=['active','initial','random','balanced','uncertain','short','matched','matched_initial']

def array(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def models(path,seed):
    mem=Memory(seed);first=Attention(seed+1);head=Attention(seed+1)
    with zipfile.ZipFile(path) as z:
        for obj,key in [(mem,'mem/1200'),(first,'head/0'),(head,'head/1000')]:
            obj.p={k:array(z,key+'/'+k) for k in obj.p}
    return mem,first,head

def physical(seed):
    rng=np.random.default_rng(seed+21)
    # First two arrays withheld from the learner. Allowed values are sampled once per axis.
    values=rng.integers(2,size=(W,A,2))
    stochastic=rng.random((W,A)).argsort(1)<2
    angles=np.arange(2)+2*rng.integers(2,size=(W,A,2))
    axis=rng.integers(2,size=(W,A,T))
    q=np.take_along_axis(angles,axis,axis=2)
    stable=np.take_along_axis(values,axis,axis=2)^(q//2)
    y=np.where(stochastic[:,:,None],rng.integers(2,size=(W,A,T)),stable)
    rank=rng.random((T,W,A)).argsort(axis=2)
    delay=passive(rng,W,256)
    return dict(ab=values.astype('uint8'),noise=stochastic,angles=angles.astype('uint8'),
                tape=(q+4*y).astype('uint8'),rank=rank.astype('uint8'),delay=delay)

def pick(scores,rank):
    # rank=0 wins ties between addresses, skip wins ties at zero.
    peak=scores.max(axis=1)
    idx=np.where(scores==peak[:,None],rank,100).argmin(1)
    return np.where(peak>0,idx,-1)

def life(mem,head,tape,rank,method,budget=None):
    n=len(tape);ii=np.arange(n)
    h=np.zeros((n,A,D),mem.dtype);visits=np.zeros((n,A),int)
    records=[];states=[];scores=[]
    for t in range(T):
        if method in ('random','matched','matched_initial'):s=np.ones((n,A))
        elif method=='balanced':s=T+1-visits
        elif method=='uncertain':
            p=mem.predict(h)
            s=(p*(1-p)).mean(2)
        else:s=head.score(h)
        a=pick(s,rank[t])
        if budget is not None:a=np.where(t<budget,a,-1)
        use=ii[a>=0];u=a[use]
        rec=np.full(n,255,'uint8')
        rec[use]=tape[use,u,visits[use,u]]
        old=h[use,u] if method!='short' else np.zeros((len(use),D),mem.dtype)
        h[use,u]=mem.update(old,rec[use])
        visits[use,u]+=1
        records.append(np.stack([a+1,rec],axis=1).astype('uint8'))
        if method=='active':
            states.append(np.where((a>=0)[:,None],h[ii,a],0.))
            scores.append(s)
    out=dict(log=np.stack(records),final=h,counts=visits.astype('uint8'))
    if method=='active':out.update(writes=np.stack(states),scores=np.stack(scores))
    return out

def passive_copy(mem,log,last=False,keep=False):
    h=np.zeros((W,A,D),mem.dtype)
    for act,obs in log.transpose(0,2,1):
        m=np.flatnonzero(act);a=act[m]-1
        hv=h[m,a] if not last else np.zeros((len(m),D),mem.dtype)
        h[m,a]=mem.update(hv,obs[m])
    return h

def history_panel(seed):
    rng=np.random.default_rng(seed+22)
    # Roles in canonical order: incomplete law, complete law, complete law, contradictory noise.
    codes=rng.integers(4,size=(PANEL,4))
    bits=rng.integers(2,size=(PANEL,4,2))
    seq=np.broadcast_to(codes,(8,PANEL,4)).copy()
    alternate=(rng.random((8,PANEL,2)).argsort(axis=0)<4)
    seq[:,:,1:3]=(seq[:,:,1:3]+alternate)%4
    y=np.take_along_axis(np.broadcast_to(bits,(8,*bits.shape)),(seq%2)[...,None],axis=-1)[...,0]^(seq//2)
    noise=rng.integers(1,255,size=PANEL)
    y[:,:,3]=(noise[None,:]>>np.arange(8)[:,None])&1
    rec=seq+4*y
    dest=rng.random((PANEL,4)).argsort(axis=1)
    shuffle=np.argsort(dest,axis=1)
    tape=np.take_along_axis(rec,shuffle[None],axis=2)
    new=(codes[:,0]+1)%4
    fresh=new+4*(bits[np.arange(PANEL),0,new%2]^(new//2))
    rank=rng.random((PANEL,4)).argsort(axis=1)
    return dict(tape=tape.astype('uint8'),address=dest.astype('uint8'),fresh=fresh.astype('uint8'),rank=rank.astype('uint8'))

def panel(mem,first,head,d):
    tape=d['tape'];ii=np.arange(PANEL);idx=d['address']
    h=mem.gru(visible(tape.reshape(8,-1)))[0].reshape(PANEL,4,D)
    u=idx[:,0];known=idx[:,1]
    out=dict(initial=h)
    swapped=h.copy()
    swapped[ii,u]=h[ii,known];swapped[ii,known]=h[ii,u]
    fresh=h.copy();repeat=h.copy()
    fresh[ii,u]=mem.update(h[ii,u],d['fresh'])
    repeat[ii,u]=mem.update(h[ii,u],tape[-1,ii,u])
    out.update(fresh_state=fresh[ii,u],repeat_state=repeat[ii,u])
    for key,net in [('active',head),('initial_head',first)]:
        for name,state in [('base',h),('swap',swapped),('fresh',fresh),('repeat',repeat)]:
            s=net.score(state)
            out[key+'/'+name]=(pick(s,d['rank'])+1).astype('uint8')
            out[key+'/'+name+'_scores']=s
    return out

def run(i,dest):
    assert i in range(16)
    seed=7100000+101*i
    path=dest/f'life_{seed}.zip'
    if path.exists():raise FileExistsError(path)
    start=time.monotonic()
    mem,first,head=models(dest/f'train_{seed}.zip',seed)
    env=physical(seed);test=history_panel(seed)
    data={'env/'+k:v for k,v in env.items()}
    for method in METHODS:
        matched={'matched':'active','matched_initial':'initial'}.get(method)
        limit=None if matched is None else data[matched+'/counts'].sum(1)
        r=life(mem,first if method=='initial' else head,env['tape'],env['rank'],method,limit)
        data.update({method+'/'+k:v for k,v in r.items()})
    passive_h=passive_copy(mem,data['active/log'])
    assert np.array_equal(passive_h,data['active/final'])
    data['last']=passive_copy(mem,data['active/log'],True)
    # A seventh address carries a distracting sequence. No old address is written.
    bank=np.concatenate([passive_h,np.zeros((W,1,D),mem.dtype)],1)
    for r in env['delay']:bank[:,A]=mem.update(bank[:,A],r)
    assert np.array_equal(bank[:,:A],data['active/final'])
    data['distractor']=bank[:,A]
    data['predicted']=mem.predict(bank[:,:A])
    data.update({'panel/'+k:v for k,v in test.items()})
    data.update({'panel/'+k:v for k,v in panel(mem,first,head,test).items()})
    # Explicitly record zero rewards; one unit of the time budget per slot.
    data['external_reward']=np.zeros((W,T),'uint8')
    save(path,dict(seed=seed,index=i,world=seed+21,panel=seed+22,worlds=W,panel_n=PANEL,
        slots=T,delay=256,runtime=time.monotonic()-start,status='complete'),data)
    print(path.name,'complete',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
