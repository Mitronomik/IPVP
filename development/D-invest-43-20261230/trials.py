from core import *
BLOCKS=range(2801,2813)
MODES=('Prior75','Prior50')
TIMES=(4,5,7,8)
SINGLE=[(d,k) for d in ['HL','LH'] for k in TIMES]
NAMES=['H','L','noise']+[d+str(k) for d,k in SINGLE]+['HLH','LHL']
REFS=['follow','invert','fixed','switch','stable','hazard','type','oracle']
def rates():
    a=[np.full(12,r) for r in [.9,.1,.5]]
    for d,k in SINGLE:
        a.append(np.where(np.arange(12)<k,.9 if d=='HL' else .1,.1 if d=='HL' else .9))
    return np.array(a+[np.repeat([.9,.1,.9],4),np.repeat([.1,.9,.1],4)]).T
R=rates()
def worlds(z):
    p=z['p'][:,None,:]
    live=p^(z['noise'][:,None,:]>=R[:,:,None]).astype('i1')
    return p,live
def outcome(z,t,slot,live):
    chosen=np.where(slot,z['y'][t],z['x'][t])
    return slot+2*chosen+8*((slot!=live)&(z['coin'][t]==0)).astype('i1')
def refs(z):
    p,live=worlds(z)
    out={}
    for nm in REFS:
        high=np.ones(live.shape[1:],dtype=object);low=high.copy()
        op=np.zeros_like(live[0]);posts=[];seq=[]
        for t in range(12):
            if nm=='invert':op[:]=1
            if nm in ('stable','hazard'):
                posts.append((high/(high+low)).astype(float))
                op=(high<low).astype('i1')
            if nm=='type':op=(R[t,:,None]<.5).astype('i1')+op*0
            slot=p[t]^op
            if nm=='fixed':slot[:]=0
            if nm=='oracle':slot=live[t]
            code=outcome(z,t,slot,live[t]);seq.append(code)
            if nm=='switch':op^=(code>=8).astype('i1')
            if nm in ('stable','hazard'):
                # Exact integer posterior ratios ensure correct ties at equal priors.
                h=np.where(op,11,19);l=30-h
                high=high*np.where(code<8,h,20-h)
                low=low*np.where(code<8,l,20-l)
                if nm=='hazard':
                    high,low=7*high+low,high+7*low
        out[nm]=np.array(seq)
        if posts:out[nm+'_prior']=np.array(posts)
    return out
def play(z,a,w,reader):
    # First 13 rows of each step are native. Next 8 are feedback interventions.
    ptr,live=worlds(z)
    base=np.array([NAMES.index(d[0]) for d,k in SINGLE])
    env=np.concatenate((live,live[:,3:11]),axis=1)
    n,m=env.shape[1:];prev=None;h=np.zeros((n*m,12))
    seq=[];pf=[]
    for t in range(12):
        p=np.tile(z['p'][t],n)
        h,y,_=step(w,features(a,p,prev),h)
        assert np.isfinite(y).all()
        op=y[:,:2].argmax(1).astype('i1')
        slot=(op if a=='Slot' else op^p).reshape(n,m)
        prob=probs(y)[np.arange(n*m),p if a=='Slot' else np.zeros(n*m,int)]
        actual=outcome(z,t,slot,env[t])
        for dictionary in reader:
            ids=dictionary[z['ids'][t],z['x'][t],z['y'][t],slot]
            assert np.array_equal(ids,actual%8//2)
        r=np.where(actual<8,1,-1)
        r[13:]=r[base]
        prev=p,slot.ravel(),r.ravel()
        seq.append(actual);pf.append(prob.reshape(n,m))
    code=np.array(seq);pr=np.array(pf)
    for i,(_,k) in enumerate(SINGLE):
        assert np.array_equal(code[:k+1,3+i]%2,code[:k+1,base[i]]%2)
        assert np.array_equal(pr[:k+1,3+i],pr[:k+1,base[i]])
    assert np.array_equal(code[:,13:]%2,code[:,base]%2)
    assert np.array_equal(pr[:,13:],pr[:,base])
    return code,pr
def exhaustive():
    rew=((np.arange(2048)[:,None]>>np.arange(10,-1,-1))&1).astype('i1')
    data=dict(reward=rew);results=[]
    for m,s in itertools.product(MODES,SEEDS):
        w=restore(read(f'{m}fitRel{s}')['path'][-1])
        x=np.zeros((2048,4));x[:,0]=1;h=np.zeros((2048,12));out=[]
        for t in range(12):
            h,y,_=step(w,x,h);out.append(y[:,:2])
            if t<11:
                x[:,1]=1;x[:,2]=2*y[:,:2].argmax(1)-1;x[:,3]=2*rew[:,t]-1
        logs=np.stack(out,1);op=logs.argmax(2);delta=np.diff(op,axis=1)
        data[m+str(s)]=logs
        inv=(op==1).any(1);rev=(delta<0).any(1)
        assert np.all(op[:,0]==op[0,0])
        for t in range(12):
            u=op[:,t].reshape(2**t,-1);assert (u==u[:,0,None]).all()
        for i,n in enumerate(NAMES):
            addr=np.where(op,1-R[:,i],R[:,i])
            p=.5+.5*addr[:,:11];weight=np.where(rew,p,1-p).prod(1)
            assert abs(weight.sum()-1)<1e-12
            results.append(dict(mode=m,seed=s,case=n,first=int(op[0,0]),inv_words=inv.sum(),
                                return_words=rev.sum(),max_changes=abs(delta).sum(1).max(),
                                min_margin=abs(logs[...,0]-logs[...,1]).min(),
                                p_invert=weight@inv,p_return=weight@rev,final_address=weight@addr[:,10:].mean(1)))
        print(m,s,op[0,0],rev.sum(),abs(delta).sum(1).max(),flush=True)
    save('tree',**data);write('tree',results)
    return data
def run():
    check()
    nets={(m,a,s):restore(read(f'{m}fit{a}{s}')['path'][-1]) for m,a,s in itertools.product(MODES,ARMS,SEEDS)}
    tree=exhaustive();cache=read('readers')
    for b in BLOCKS:
        z=tape(43,b,256)
        save(f'base{b}',**z,**refs(z))
        for m,a in itertools.product(MODES,ARMS):
            arr={}
            for s in SEEDS:
                code,pr=play(z,a,nets[m,a,s],cache['id'+str(s)])
                if a=='Rel':
                    idx=np.einsum('tij,t->ij',code[:-1,:13]<8,1<<np.arange(10,-1,-1))
                    pred=tree[m+str(s)].argmax(2)[idx].transpose(2,0,1)
                    assert np.array_equal(pred,code[:,:13]%2^z['p'][:,None,:])
                v,ii=np.unique(pr,return_inverse=True)
                assert len(v)<=65536
                ii=ii.reshape(pr.shape).astype('u2')
                assert np.array_equal(v[ii],pr)
                arr.update({'code%d'%s:code,'v%d'%s:v,'i%d'%s:ii})
            save(f'{m}{a}{b}',**arr)
        print(b,'paired forks, clamped choices, both vocabularies and all Rel paths OK',flush=True)
if __name__=='__main__':run()
