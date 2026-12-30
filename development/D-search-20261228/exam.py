from learn import *
POLICIES=('native','noR','noL','fixed')
def plan(p,label):
    # 0 stop; 1 expand; 2 repeat; 3 neighbour. -1 denotes unavailable in files.
    q=np.full((len(states),4),np.inf)
    q[:,0]=p[:,2]
    q[:,1]=p[:,3]+.08
    for d in reversed(range(16)):
        ix=np.flatnonzero(depth==d)
        fut=q[child[ix]].min(2)
        for k,fee in [(0,.002),(1,.003)]:
            if (k==0 and label=='noR') or (k==1 and label=='noL'):continue
            q[ix,k+2]=fee+p[ix,k]*fut[:,2*k]+(1-p[ix,k])*fut[:,2*k+1]
    action=q.argmin(1)
    if label=='fixed':
        action=np.where(depth<16,np.where(depth<8,2,3),action)
    return action,np.where(np.isfinite(q),q,-1.)
def play(obs,act):
    n=len(obs)
    path=np.full((n,17),-1,dtype='i2')
    state=np.zeros(n,dtype='i2')
    active=np.ones(n,bool)
    for t in range(17):
        path[active,t]=state[active]
        action=act[state]
        active&=action>=2
        if not active.any():break
        ix=np.flatnonzero(active)
        k=action[ix]-2
        st=state[ix]
        m=states[st,2*k]+states[st,2*k+1]
        answer=obs[ix,k,m]
        state[ix]=child[st,2*k+(~answer).astype(int)]
    assert not active.any() and (act[state]<2).all()
    return path,state
def hidden(d):
    # A finite pre-assigned script indexed by hidden occasion (not just visible x).
    slots=np.column_stack([np.unpackbits(d['table'],axis=1,count=179),
                           np.unpackbits(d['fresh'],axis=1,count=17)])
    save('U_slots',bits=np.packbits(slots,axis=1))
    return np.stack((slots[:,128:145]==slots[:,179:196],slots[:,145:162]==slots[:,162:179]),1)
def run():
    generate(False)
    obs={k:load(k+'_outcome_0')['obs'] for k in KINDS}
    obs['U']=hidden(load('test_world_0'))
    assert np.array_equal(obs['U'],obs['N'])
    for s in SEEDS:
        p=load(f'net_{s}')['forecast']
        for label in POLICIES:
            act,q=plan(p,label)
            paths={};last={}
            for key,observations in obs.items():
                paths[key],last[key]=play(observations,act)
            assert np.array_equal(paths['N'],paths['U'])
            if label=='noR':assert np.array_equal(paths['N'],paths['T'])
            if label=='noL':assert np.array_equal(paths['H'],paths['T'])
            save(f'paths_{s}_{label}',values=q,action=act.astype('i1'),**paths,**{k+'end':v for k,v in last.items()})
    print('All choices saved before fixed degree-four diagnostic',flush=True)
    quartic()
    print('Quartic comparison complete')
if __name__=='__main__':run()
