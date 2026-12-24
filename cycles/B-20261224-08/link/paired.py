"""Symmetric counterfactual pretraining: permute only B and C in passive recordings."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from world import *
import learner
CODES=np.array([0,3,4,7,8,11,15])
MEMBERS=('AB','AC')
CASES=('novel','familiar','fault','stable','fixed_new','fixed_old')

def relabel(v,s):
    if s==0:return v
    kind=(v%8)//2
    return v^np.where((kind==1)|(kind==2),6,0).astype('uint8')

def record(seed):
    previous=learner.TRAIN
    learner.TRAIN=CODES
    try:
        rng=np.random.default_rng(seed+11)
        rows=np.empty((STEPS,25,N),'uint8')
        for j in range(STEPS):
            rows[j],law=history(rng,N)
            assert np.all(law%2==law//2%2) and not (law==12).any()
        x,ll,views=separate(np.random.default_rng(seed+12))
    finally:learner.TRAIN=previous
    return rows,x,ll,views

def from_rec(seed,raw,s,store):
    rows,x,ll,views=raw
    m=State(seed);r=Router(seed+1)
    tag=MEMBERS[s]+'/'
    m.snapshot(store,tag+'mem/0');r.snapshot(store,tag+'head/0')
    track=[]
    pp=relabel(rows,s)
    for j,f in enumerate(pp,1):
        track.append(m.loss(f));m.step()
        if j in [800,1600]:m.snapshot(store,tag+'mem/'+str(j))
    store[tag+'loss_mem']=np.array(track)
    xx=relabel(x,s);vv=relabel(views,s)
    if s:vv=vv[:,:,[0,2,1,3]]
    assert (vv[0]%8//2==np.arange(4)).all()
    features,target=pairs(m,xx,ll,vv)
    digest=hashlib.sha256();track=[]
    for j,ix in enumerate(schedule(seed),1):
        digest.update(ix.astype('<u4').tobytes())
        track.append(r.loss(features[ix],target[ix]));r.step()
        if j in (500,1000):r.snapshot(store,tag+'head/'+str(j))
    store[tag+'loss_head']=np.array(track)
    return m,r,digest.hexdigest()

def testenv(seed):
    world=worlds(seed)
    return {k:world[k] for k in ('past','available','rank')}

def law_of(s,c):
    if c in ('novel','fixed_new'):return (12,10)[s]
    if c=='familiar':return (4,2)[s]
    return 15

def testcase(m,r,env,s,c):
    active=not c.startswith('fixed')
    which=law_of(s,c)
    avail=env['available']
    h=m.gru(observe(env['past'],m.dtype))[0]
    start=h.copy()
    first=avail[:,0]
    # The initial reading is identical between every conflict arm.
    answer=1-first%2 if c in ('stable','fixed_old') else first%2
    event=(first+8*answer).astype('uint8')
    h=m.update(h,event)
    states=[start,h.copy()]
    seen=[event];actions=[];scores=[]
    for t in range(T if active else 4):
        p=m.predict(h)
        # Router sees just A and D as possible tests. B and C never enter this choice.
        q=avail[:,[0,3]]
        features=np.stack([np.take_along_axis(p,q,1),np.take_along_axis(p,q^1,1)],2)
        vals=r.score(features)
        rank=env['rank'][t][:,[0,3]]
        top=vals.max(1)
        ix=np.where(vals==top[:,None],rank,100).argmin(1)
        choice=np.where(top>0,3*ix,-1) if active else np.zeros(W,int)
        k=np.where(choice>=0)[0];slot=avail[k,choice[k]]
        y=response(which,slot)
        obs=np.full(W,255,'uint8')
        obs[k]=slot+8*y
        h[k]=m.update(h[k],obs[k])
        seen.append(obs);actions.append((choice+1).astype('uint8'))
        scores.append(vals)
        if t==0 or t+1==(T if active else 4):states.append(h.copy())
    allstates=np.stack(states)
    return dict(observed=np.stack(seen),actions=np.stack(actions),scores=np.stack(scores),
                states=allstates,pred=m.predict(allstates))

def run(i,dest):
    assert i in range(16)
    seed=8200000+101*i
    path=dest/f'paired_{seed}.zip'
    if path.exists():raise FileExistsError(path)
    start=time.monotonic();raw=record(seed)
    data=dict(stream=pack(raw[0]),prefix=pack(raw[1]),length=raw[2],views=pack(raw[3]))
    e=testenv(seed)
    data.update({'env/'+k:v for k,v in e.items()})
    for s,tag in enumerate(MEMBERS):
        m,r,digest=from_rec(seed,raw,s,data)
        for c in CASES:
            out=testcase(m,r,e,s,c)
            assert np.isin(out['actions'],[0,1,4]).all()
            assert np.isin(out['observed'][out['observed']!=255]%8//2,[0,3]).all()
            for k,v in out.items():
                assert np.isfinite(v).all()
                data[f'{tag}/{c}/{k}']=v
            if c=='fault':
                for arm in ['novel','familiar']:
                    assert np.array_equal(data[f'{tag}/{arm}/actions'][0],out['actions'][0])
    for c in ['fixed_new','fixed_old']:
        assert np.array_equal(data[f'AB/{c}/observed'],data[f'AC/{c}/observed'])
    save(path,dict(index=i,seed=seed,trainAB=CODES.tolist(),trainAC=[0,5,2,7,8,13,15],
        menu=[0,3],permute=[0,2,1,3],stages=['before','first','one','end'],
        order_hash=digest,external_reward=0,world=seed+21,seconds=time.monotonic()-start,status='complete'),data)
    print(path.name,'complete',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
