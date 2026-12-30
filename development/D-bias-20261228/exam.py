"""Chronological decision making. No learner sees counterfactual feedback."""
from plan import *
WORLDS=('B','C','stable','dead','BC','CB')
POLICIES=('native','h1','h8','coin')
def env(d,k):
    groups,errors=world.panel(d,{'stable':'stable','dead':'dead'}.get(k,'B'))
    if k in ('BC','CB'):
        switched=world.panel(d,'C')[1]
        errors[72:]=switched[72:]
    if k in ('C','CB'):errors=errors[:,:,[0,2,1]]
    return groups,errors
def simple_rule(g,e):
    history=[[[] for _ in range(3)] for _ in range(len(g[0]))]
    a=np.zeros_like(g)
    for i,buf in enumerate(history):
        m=[0,0,0]
        for t,ct in enumerate(g[:,i]):
            j=m[ct]
            a[t,i]=j
            b=buf[ct]
            b.append(int(e[t,i,j]))
            if (j==0 and len(b)>=6 and sum(b[-6:])>=3) or (j==1 and len(b)>=3 and sum(b[-3:])>=2):
                m[ct]+=1
                b.clear()
    return a
def simulate(d,k,policy,w,ix,actions):
    groups,e=env(d,k)
    fb=e
    if policy=='masked':
        fb=env(d,'dead')[1]
        if k=='C':fb=fb[:,:,[0,2,1]]
    n=groups.shape[1];r=np.arange(n)
    h=np.zeros((n,model.D));counts=np.zeros((n,3,4),dtype='i2')
    store=[];p_hash=hashlib.sha256()
    for t,ctx in enumerate(groups):
        prob=model.sig(h@w[4]+w[5]).reshape(n,3,3)[r,ctx]
        p_hash.update(prob.tobytes())
        proposal=np.argmin(prob+model.FEE,axis=1)
        idx=ix[tuple(counts[r,ctx].T)]
        assert idx.min()>=0 and idx.max()<actions.shape[1]
        alt=(proposal>0)&(idx!=0)
        a=proposal.copy()
        if policy=='coin':a[alt]=1+d['coin'][t,alt]
        if policy in ('h1','h8','masked'):
            a[alt]=1+actions[int(policy!='h1'),idx[alt]]
        feedback=fb[t,r,a]
        mistake=e[t,r,a]
        store.append((proposal+4*a+16*mistake+32*feedback).astype('u1'))
        h,_=model.step(h,ctx*6+2*a+feedback,w)
        use=a>0
        counts[r[use],ctx[use],2*(a[use]-1)+feedback[use]]+=1
    return dict(code=np.stack(store),sha=p_hash.hexdigest())
def decode(code):
    return code%4,(code//4)%4,(code//16)%2,code//32
def run():
    d=world.draw(np.random.default_rng(283002),2048,40,False)
    d['coin']=np.random.default_rng(283003).integers(2,size=d['order'].shape,dtype='u1')
    save('exam',**d)
    assert np.array_equal(env(d,'B')[1][:,:,[0,2,1]],env(d,'C')[1])
    assert np.array_equal(env(d,'BC')[1][:,:,[0,2,1]],env(d,'CB')[1])
    save('rules',**{k:simple_rule(*env(d,k)) for k in WORLDS})
    states,ix,kids=graph()
    for s in SEEDS:
        w=fixed(s)
        a=load('plan_'+str(s))['actions']
        for k in WORLDS:
            pack={}
            for p in POLICIES+(('masked',) if k in ('B','C') else ()):
                z=simulate(d,k,p,w,ix,a)
                pack[p]=z['code'];pack[p+'_sha']=z['sha']
            save(f'run_{s}_{k}',**pack)
            print(s,k,flush=True)
if __name__=='__main__':run()
