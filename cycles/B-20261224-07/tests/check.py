from world import *
from itertools import product
import copy
def check():
    rng=np.random.default_rng(19021)
    mem=Memory(32010,'float64');net=Attention(32011,'float64')
    seq=passive(rng,29,13)
    assert np.array_equal(seq,unpack(encode(seq),seq.shape))
    # Every sensory symbol has a unique representation.
    assert len(set(map(tuple,visible(np.arange(8)))))==8
    inp=passive(rng,96,12,True);ll=rng.integers(11,size=96)
    h,b,a=pool(mem,inp,ll)
    args=(h.reshape(-1,4,D),b.reshape(-1,4),a.reshape(-1,4))
    parts=[]
    for obj,features in [(mem,(seq,)),(net,args)]:
        value=obj.loss(*features);grad=copy.deepcopy(obj.g)
        for rep in range(12):
            tang={k:rng.normal(size=v.shape) for k,v in obj.p.items()}
            def calc(e):
                other=copy.deepcopy(obj)
                for k,v in tang.items():other.p[k]+=e*v
                return other.loss(*features)
            parts.append(abs((calc(1e-6)-calc(-1e-6))/2e-6-sum((grad[k]*v).sum() for k,v in tang.items())))
    assert max(parts)<1e-7
    print('24 derivative checks, maximum error',max(parts))
    # Directly enumerate one saved observation or none.
    hh,x,y=args;l=net.score(hh)
    weights=softmax(np.c_[l,np.zeros(len(l))],axis=1)
    direct=[]
    for j in range(5):
        losses=x.copy()
        if j<4:losses[:,j]=y[:,j]
        direct.append(losses.mean(1))
    assert abs(net.loss(*args)-(weights*np.array(direct).T).sum(1).mean())<1e-12
    # Histories with identical available readings but opposite hidden answers.
    w=physical(991)
    assert (w['noise'].sum(1)==2).all()
    tape=w['tape']
    q=tape%4;ans=tape//4
    assert np.array_equal(np.take_along_axis(w['angles'],q%2,axis=2),q)
    assert np.all((np.take_along_axis(w['ab'],q%2,axis=2)^(q//2)==ans)[~w['noise']])
    for x,y,angle in product(range(2),range(2),range(4)):
        assert ((x,y)[angle%2]^(angle//2))!=((x,y)[angle%2]^((angle^2)//2))
    assert np.all((w['angles']^2)[:,:,:,None]!=q[:,:,None,:])
    # Vary target on every unread branch. Earlier choices and the first action must be identical.
    a=life(mem,net,tape,w['rank'],'active')
    changed=tape.copy()^4
    b=life(mem,net,changed,w['rank'],'active')
    assert np.array_equal(a['log'][0,:,0],b['log'][0,:,0])
    for j in range(A):
        for t in range(T):changed[:,j,t]=np.where(a['counts'][:,j]>t,tape[:,j,t],changed[:,j,t])
    b=life(mem,net,changed,w['rank'],'active')
    assert np.array_equal(a['log'],b['log'])
    assert np.array_equal(passive_copy(mem,a['log']),a['final'])
    t=history_panel(992);u=np.arange(PANEL)
    tape=t['tape'][:,u,t['address'][:,0]]
    assert np.all(tape==tape[:1]) and np.all(t['fresh']%2!=tape[0]%2)
    for r in [1,2]:
        seen=t['tape'][:,u,t['address'][:,r]]
        assert np.all((seen%2).sum(0)==4)
    noise=t['tape'][:,u,t['address'][:,3]]
    assert np.all((noise%4)==(noise[0]%4)) and np.all(noise.min(0)!=noise.max(0))
    assert (pick(np.zeros((PANEL,4)),t['rank'])==-1).all()
    print('All branches, complementary targets, hidden readings, matched histories, free wait and replay passed')
if __name__=='__main__':check()
