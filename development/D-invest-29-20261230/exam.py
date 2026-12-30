from train import *
from hashlib import sha256
BLOCKS=range(1401,1413)
METHODS=['Native','NoAge','StaticTrain','Clamp','Init','Periodic','Always','Never','Even','Random']
ENVS=['Noise','Recovery','Loss','Stable','Slow','Fast']
def check():
    for line in Path('LOCK.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert sha256(Path(f).read_bytes()).hexdigest()==h
def state_table():
    # 1 is empty, the binary digits after the leading 1 encode the signs, minus then plus
    mem=np.zeros((512,8),'i1')
    for j in range(2,512):mem[j]=np.r_[mem[j//2,1:],2*(j%2)-1]
    states=np.repeat(mem,17,axis=0)
    age=np.tile(np.arange(17),512)
    data=[]
    for i,s in enumerate(SEEDS):
        scores=[]
        for p,arm in enumerate(['Native','NoAge','StaticTrain','Native','Native']):
            w=unpack(read(arm+str(s))['path'][0 if p==4 else -1])
            v=forward(w,xview(states,age,p in (1,3)))[0].reshape(512,17)*8
            scores.append(v)
        data.append(scores)
    values=np.stack(data)
    assert np.isfinite(values).all()
    wait=np.full(values.shape,-1,'i1')
    for j in range(16,-1,-1):
        go=values[...,j]>0
        wait[...,j]=np.where(go,0, np.where(wait[...,min(16,j+1)]>=0,wait[...,min(16,j+1)]+1,-1))
    save('lookup',states=mem,values=values,wait=wait)
    return values,wait
def situations(b):
    r=rng(b,20);T=r.integers(32,64,64)
    d=sample(r,64,96)
    change=np.arange(96)[None,:]>=T[:,None]
    envs=np.stack([np.zeros_like(change),change,~change,np.ones_like(change),reset_path(d,.02),reset_path(d,.12)]).astype('i1')
    y,sig=map(np.stack,zip(*(outcomes(d,reg) for reg in envs)))
    order=rng(b,21).random((64,96)).argsort(1)
    return dict(**d,T=T.astype('i1'),envs=envs,y2=y,signal=sig,order=order.astype('i1'))
def schedules(n,order):
    t=np.arange(97,dtype='i4')
    # integer locations floor((j+.5)*96/n), j=0..n-1
    even=np.zeros((*n.shape,96),bool)
    ix=np.nonzero(t[:96]<n[...,None])
    target=((2*ix[-1]+1)*48)//n[ix[:-1]]
    even[(*ix[:-1],target)]=True
    random=order.argsort(1)<n[...,None]
    assert np.array_equal(even.sum(-1),n) and np.array_equal(random.sum(-1),n)
    return even,random
def test(b,values,g):
    d=situations(b)
    shape=(5,5,6,64)
    idx=np.ones(shape,dtype='i2');age=np.zeros(shape,dtype='i1')
    histories=[];ages=[];actions=[]
    i=np.arange(5)[:,None,None,None];j=np.arange(5)[None,:,None,None]
    for t in range(96):
        buy=values[i,j,idx,age]>0
        actions.append(buy);histories.append(idx.copy());ages.append(age.copy())
        obs=buy[...,None]*d['signal'][:,:,t]
        for flip in np.moveaxis(obs,-1,0):
            child=idx*2+(flip>0)
            idx=np.where(flip==0,idx,np.where(child>=512,256+child%256,child))
        age=np.where(obs[...,0]!=0,0,np.minimum(age+1,16)).astype('i1')
    picks=np.stack(actions,-1);initial=picks[:,0]
    extra=np.empty_like(picks)
    extra[:,0]=np.stack([periodic(z,g) for z in d['signal']])
    extra[:,1]=True;extra[:,2]=False
    extra[:,3],extra[:,4]=schedules(initial.sum(-1),d['order'])
    m=np.concatenate([picks,extra],axis=1)
    pre=np.arange(96)<d['T'][:,None]
    assert np.array_equal(m[:,:8,0,:,0],m[:,:8,1,:,0])
    assert not ((m[:,:8,0]!=m[:,:8,1])&pre).any()
    assert not ((m[:,:8,3]!=m[:,:8,2])&pre).any()
    assert (m[:,8:].sum(-1)==initial[:,None].sum(-1)).all()
    save(f'exam{b}',**d,state=np.stack(histories,-1),age=np.stack(ages,-1),buy=m,paid2=m*d['y2'])
    print(b,m.size,'choices',flush=True)
if __name__=='__main__':
    check();values,_=state_table();g=int(read('cal')['g'])
    for b in BLOCKS:test(b,values,g)
