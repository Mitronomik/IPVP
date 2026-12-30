"""New paired tapes, reference policies and exact forced histories."""
from model import *
SCEN=('H','L','H100','L100','noise','HL','LH','sameH','sameL')
MODES=('reset','positive')
REFS=('follow','invert','switch','fixed','bayes','type','oracle')
def reliability(label):
    rate={'H':(.9,.9),'L':(.1,.1),'H100':(1.,1.),'L100':(0.,0.),'noise':(.5,.5),
          'HL':(.9,.1),'LH':(.1,.9),'sameH':(.9,.9),'sameL':(.1,.1)}
    return np.repeat(rate[label],6)[:,None]
def cases(z):
    return {nm:environment(z,reliability(nm),nm.startswith('same')) for nm in SCEN}
def combine(z,env):
    names=list(SCEN)+['H','L']*2
    inputs={k:np.tile(v,(1,len(names))) for k,v in z.items() if k!='regime'}
    joined=tuple(np.hstack([env[n][j] for n in names]) for j in range(3))
    return inputs,joined
def play(a,w,z,env,rd):
    n=z['p'].shape[1];width=n//13;idx=np.arange(n)//width
    h=np.zeros((n,12));prev=None;out=[];proba=[]
    for t,p in enumerate(z['p']):
        x=features(a,p,prev)
        if t:
            reset=(idx==9)|(idx==10)
            x[reset]=features(a,p[reset])
            h[reset]=0
            x[idx>=11,3]=1
        h,y,_=step(w,x,h)
        assert np.isfinite(y).all()
        act=y[:,:2].argmax(1).astype('i1')
        slot=act if a=='Slot' else act^p
        chosen,rew=payoff(z,env,rd,t,slot)
        prev=(p,slot,rew)
        out.append(slot+2*chosen+8*(rew<0).astype('i1'))
        proba.append(probs(y)[np.arange(n),p if a=='Slot' else np.zeros(n,int)])
    code=np.array(out).reshape(12,13,width)
    prob=np.array(proba).reshape(12,13,width)
    for i,j,end in ((0,1,1),(7,8,7),(9,10,12),(11,12,12)):
        assert (code[:end,i]%2==code[:end,j]%2).all()
        assert np.array_equal(prob[:end,i],prob[:end,j])
    return code,prob
def refs(z,label,env,rd):
    n=z['p'].shape[1];live,other,_=env;rate=reliability(label)
    paths={};post=[]
    for policy in REFS:
        odds=np.full(n,3.);inv=np.zeros(n,dtype='i1');values=[]
        for t,p in enumerate(z['p']):
            slot=p
            if policy=='invert':slot=1-p
            if policy=='fixed':slot=np.zeros_like(p)
            if policy=='switch':slot=p^inv
            if policy=='type':slot=p if rate[t,0]>=.5 else 1-p
            if policy=='oracle':slot=live[t]
            if policy=='bayes':
                post.append(odds/(1+odds))
                slot=p^(odds<1).astype('i1')
            chosen,rew=payoff(z,env,rd,t,slot)
            values.append(slot+2*chosen+8*(rew<0).astype('i1'))
            inv^=(rew<0).astype('i1')
            if policy=='bayes':
                ratio=np.where(rew>0,19/11,1/9)
                odds*=np.where(z['x'][t]==other[t],1.,np.where(slot==p,ratio,1/ratio))
        paths[policy]=np.array(values)
    paths['posterior']=np.array(post)
    return paths
def grid():
    # logit axes [forced invert, pointer sequence, reward sequence, current pointer, action]
    bits=np.array(list(itertools.product((0,1),repeat=6)),dtype='i1')
    index=np.indices((2,64,64,2),dtype='i2').reshape(4,-1)
    inv,ip,ir,now=index
    return bits,inv.astype('i1'),bits[ip].T,2*bits[ir].T-1,now.astype('i1')
def probe(a,w):
    bits,inv,p,r,now=grid()
    h=np.zeros((len(inv),12));prev=None
    for i in range(6):
        h,_,_=step(w,features(a,p[i],prev),h)
        prev=(p[i],p[i]^inv,r[i])
    _,y,_=step(w,features(a,now,prev),h)
    return y[:,:2].reshape(2,64,64,2,2)
def run():
    check()
    nets={(a,s):restore(read(f'fit{a}{s}')['path'][-1]) for a in ARMS for s in SEEDS}
    readers=read('readers')
    save('probes',bits=grid()[0],**{a+str(s):probe(a,w) for (a,s),w in nets.items()})
    for b in BLOCKS:
        z=tape(4,b,256);env=cases(z);allz,alle=combine(z,env)
        ref=[refs(z,n,env[n],readers['id11'][0]) for n in SCEN]
        save(f'base{b}',**z,**{k:np.stack([r[k] for r in ref],axis=1) for k in ref[0]})
        for a in ARMS:
            records={}
            for s in SEEDS:
                rd=readers['id'+str(s)]
                code,p=play(a,nets[a,s],allz,alle,rd[0])
                # Re-evaluate the exact physical lookups for the reflected dictionary.
                # Same selected outcomes at every step imply identical next input by induction.
                slot=code.reshape(12,-1)%2
                for t in range(12):
                    chosen,rewards=payoff(allz,alle,rd[1],t,slot[t])
                    assert np.array_equal(slot[t]+2*chosen+8*(rewards<0),code[t].ravel())
                records['code'+str(s)]=code
                values,idx=np.unique(p,return_inverse=True)
                records['values'+str(s)]=values
                records['idx'+str(s)]=idx.reshape(p.shape).astype('u2')
                assert len(values)<65536 and np.array_equal(values[records['idx'+str(s)]],p)
            save(f'paths{a}{b}',**records)
        print(b,'two dictionaries consistent, 10 networks, 7 references',flush=True)
if __name__=='__main__':run()
