"""Paired evaluation with policies isolated along their trajectory axes."""
from world import *
from itertools import product
from hashlib import sha256
BLOCKS=range(1301,1313)
REG=('stable','moving','noise','stable_to_noise','noise_to_stable')
POL=('Native','Init','Blank','Fixed','Context','Bayes8','Oracle')
PAIRS=np.array([(2,2),(2,6),(6,2),(6,6)],dtype='i1')
def check():
    for line in Path('LOCK.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert sha256(Path(f).read_bytes()).hexdigest()==h
def networks():
    return [[unpack(read(f'weights{s}')['path'][j]) for j in [-1,0]] for s in SEEDS]
def cases(b):
    r=rng(b,20)
    ix=r.random((32,6,4)).argsort(-1).reshape(32,24)
    h,c=PAIRS[ix].transpose(2,0,1)
    rho=np.array([[2]*24,[1]*24,[0]*24,[2]*12+[0]*12,[0]*12+[2]*12],dtype='i1')
    base,u=tape(r,32*24)
    return dict(h=h,c8=c,rho=rho,base=base.reshape(32,24,8),u=u.reshape(32,24,8,8))
def facts(data):
    h,c,base,u=[np.tile(data[key].reshape((768,)+data[key].shape[2:]),(5,)+(1,)*(data[key].ndim-2)) for key in ('h','c8','base','u')]
    rho=np.repeat(data['rho'],32,axis=0).ravel()
    f=paths(base,u,rho)
    rr,ss=zip(*(pay(base,f,h,c,np.full(len(h),k)) for k in K))
    return dict(ledger8=np.stack(rr,-1).reshape(5,32,24,9),first=np.stack(ss,1).reshape(5,32,24,9,2),
                expectation=exact(rho,h,c).reshape(5,32,24,9))
def probe(nets):
    mem=np.array([[0]*(8-n)+list(bits) for n in range(9) for bits in product((-1,1),repeat=n)],dtype='i1')
    assert mem.shape==(511,8)
    q=np.array([[4*forward(w[0],features(mem,np.full(511,h),np.full(511,c)))[0] for h,c in PAIRS] for w in nets])
    save('memory',states=mem,offers=PAIRS,pred=q)
def run(b,nets,cal):
    d=cases(b);f=facts(d)
    count=160
    mem=np.zeros((5,7,count,8),dtype='i1')
    selections=[];past=[];earned=[];exposed=[];profiles=[]
    for t in range(24):
        h,c=[np.tile(d[key][:,t],5) for key in ('h','c8')]
        cand=np.empty(mem.shape[:-1],dtype='i1')
        past.append(mem.copy());scores=[]
        for i,(w,w0) in enumerate(nets):
            q=np.stack([4*forward(w,features(mem[i,0],np.full(count,H),np.full(count,C)))[0] for H,C in PAIRS],1)
            scores.append(q)
            cand[i,0]=forward(w,features(mem[i,0],h,c))[0].argmax(1)
            assert np.array_equal(cand[i,0],q[np.arange(count),2*(h==6)+(c==6)].argmax(1))
            cand[i,1]=forward(w0,features(mem[i,1],h,c))[0].argmax(1)
            cand[i,2]=forward(w,features(mem[i,2],h,c))[0].argmax(1)
            cand[i,3]=cal[i]
            cand[i,4]=values(.5*h,c).argmax(1)
            v=mem[i,5]
            posterior=(v.min(1)>=0)/(1+np.exp2(-(v!=0).sum(1)))
            cand[i,5]=values(h*posterior,c).argmax(1)
            cand[i,6]=f['expectation'][:,:,t].reshape(count,9).argmax(1)
        rr=f['ledger8'][:,:,t].reshape(count,9)[np.arange(count),cand]
        paid=f['first'][:,:,t].reshape(count,9,2)[np.arange(count),cand]
        selections.append(cand);earned.append(rr);exposed.append(paid)
        profiles.append(np.stack(scores))
        memory(mem.reshape(-1,8),paid.reshape(-1,2))
        mem[:,2]=0
    def shape27(seq):
        ar=np.stack(seq,axis=3)
        return ar.reshape(5,7,5,32,24,*ar.shape[4:])
    ks=shape27(selections)
    assert np.all(ks[:,:6,:,:,0]==ks[:,:6,:1,:,0])
    q=np.stack(profiles,axis=2).reshape(5,5,32,24,4,9)
    assert np.isfinite(q).all()
    save(f'exam{b}',**d,**f,k=ks,mem=shape27(past),net8=shape27(earned),paid=shape27(exposed),
         probe_k=q.argmax(-1).astype('i1'))
    print(b,ks.size,flush=True)
if __name__=='__main__':
    check();nets=networks();probe(nets)
    for b in BLOCKS:run(b,nets,[int(read(f'cal{s}')['fixed']) for s in SEEDS])
