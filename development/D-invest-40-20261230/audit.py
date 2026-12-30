"""Saved histories, alternate GRU and independent two-way softmax."""
from trials import *
def training():
    fits={(a,s):read('fit'+name(a,s)) for a,s in networks()}
    for (a,s),z in fits.items():
        assert len(z['path'])==25 and np.isfinite(z['path']).all()
        assert np.array_equal(flat(init(a,s)),z['path'][0])
        if a in LEARN:assert np.array_equal(z['path'][0,:-16],fits['Key',s]['path'][0])
    counts=[];total=0
    for j in range(480):
        rng0=np.random.default_rng([2026123038,3,j+1])
        k,b,r,q=rng0.integers(3,size=(4,128),dtype='i1')
        coins=rng0.integers(2,size=(12,128,3),dtype='i1')
        order=PERM[rng0.integers(6,size=64)]
        err=rng0.integers(2,size=(64,3))
        b2=b.copy();b2[:64]=(q[:64]+np.array([0,0,0,0,1,2])[rng0.integers(6,size=64)])%3
        counts.append([j+1,*np.bincount(r[:64],minlength=3),*np.bincount(r[64:],minlength=3)])
        for (m,_),z in fits.items():
            code=z['selected'][j];act=code%4
            assert act.max()<3
            new=b2 if not m.startswith('Free') else b
            live=np.repeat(np.stack([k,k,np.where(r==0,k,new),np.where(r==1,new,k)]),3,axis=0)
            good=(live==act)|(np.take_along_axis(coins,act[...,None],axis=-1)[...,0]==1)
            if not m.startswith('Free'):
                assert (act[:6,:64]==np.vstack([order.T,order.T])).all() and (act[6:8,:64]==q[:64]).all()
            if not m.startswith('Free'):
                good[:8,:64]=True
                for a in range(3):
                    i=np.where(k[:64]!=a)[0]
                    good[(order[i]==a).argmax(1)+err[i,a]*3,i]=False
            assert np.array_equal(code<4,good)
            assert np.allclose(z['stats'][j,-2:],[2*good.mean()-1,(act==live).mean()],atol=1e-14,rtol=0)
            total+=code.size
    if not Path('results/training_routes.csv').exists():write('training_routes',[dict(zip(['batch','firstAAA','firstABB','firstABA','restAAA','restABB','restABA'],r)) for r in counts])
    print('training positions',total,'route counts per tape',np.sum(counts,0)[1:],flush=True)
    return {k:z['path'][-1] for k,z in fits.items()}
def decode(a,w,ctx,code,keys,mode='own'):
    # ctx is the true physical slot at each step, including the requested decision.
    n=len(keys);i=np.arange(n);h=np.zeros((n,9));log=[]
    m=np.zeros((n,2,6))
    for t,slot in enumerate(ctx):
        if t:
            act=code[t-1]%4;ok=code[t-1]<4
            add=np.eye(3)[act]
            m[i,ctx[t-1],:3]+=add*ok[:,None]
            m[i,ctx[t-1],3:]=np.maximum(m[i,ctx[t-1],3:],add*(~ok[:,None]))
        q=keys[i,slot]
        if a in ('GRU','Flat'):
            x=np.hstack([m[:,0],m[:,1],keys[:,0],keys[:,1],q])
        else:
            if mode=='delete' and t==len(ctx)-1:m[i,slot]=0
            if a=='Key' or mode=='key':att=np.eye(2)[slot]
            elif a=='Mix' or mode=='mix':att=np.full((n,2),.5)
            else:
                logits=np.einsum('bi,ij,bkj->bk',q,w[-1],keys)
                att=np.exp(logits);att/=att.sum(1,keepdims=True)
                if mode=='false':att=att[:,::-1]
            x=np.einsum('bi,bij->bj',att,m)
        if a=='GRU':
            g=np.hstack([x,h])@w[0]+w[1]
            z,r=np.split(.5+.5*np.tanh(g/2),2,axis=1)
            h=h*(1-z)+z*np.tanh(np.hstack([x,h*r])@w[2]+w[3])
            y=h@w[4]+w[5]
        else:y=np.tanh(x@w[0]+w[1])@w[2]+w[3]
        log.append(y[:,:3])
    return np.stack(log)
def diagnostics(weights):
    ids,first,k,q=np.array(list(itertools.product(range(48),range(2),range(3),range(3)))).T
    table={(r['arm'],r['lex'],int(r['seed'])):r for r in rows('diagnostic')}
    gap=0;count=0
    for (a,s),v in weights.items():
        w=restore(a,v);z=read('probe'+name(a,s))
        for lex in LEX:
            keys=tags(ids,lex);r=table[a,lex,s];hit={}
            for nm in MAIN+STRONG:
                seq=[j+4*(k!=j) if t==0 else np.full(len(k),j) for j in range(3) for t in range(2)]
                new=[q,q]
                if nm[-1] in '12':
                    new=[4+(q+d)%3 for d in ([1,2] if nm[-1]=='1' else [2,1])]
                if nm.startswith(('Stay','Return')):new.append(q)
                old=nm.startswith(('G','Return'))
                ctx=[first]*6+[first if nm=='G' else 1-first]*len(new)+[first if old else 1-first]
                for mode in ('own','mix','key','swap','false','delete'):
                    label=lex+mode+nm
                    if label not in z:continue
                    y=decode(a,w,ctx,seq+new,keys,mode)[-1]
                    gap=max(gap,abs(y-z[label]).max());count+=len(k)
                    assert (y.argmax(1)==z[label].argmax(1)).all()
                    t0=y.argmax(1)==(k if old else q);hit[mode,nm]=t0
                    if mode=='own':assert float(r[nm])==t0[k!=q].mean()
            for typ,lst in [('Joint',MAIN),('Strong',STRONG)]:
                hh=np.stack([hit['own',nm] for nm in lst]).all(0)
                assert hh[k!=q].mean()==float(r[typ])
                if typ=='Joint':assert hh.reshape(96,3,3).all(1).mean()==float(r['triples'])
            if a in LEARN:
                for mode in MODES[1:]:
                    assert np.stack([hit[mode,nm] for nm in MAIN]).all(0)[k!=q].mean()==float(r[mode])
                assert hit['delete','Return'].mean()==float(r['delete'])
    print('controlled vectors',count,'max discrepancy',gap,flush=True)
    assert gap<1e-10
def native(weights):
    total=0
    table={(r['arm'],r['lex'],int(r['seed']),int(r['block'])):r for r in rows('natural')}
    for b in BLOCKS:
        d=read('native'+str(b));coin=np.random.default_rng([2026123040,4,b]).integers(2,size=(12,64,3),dtype='i1')
        assert np.array_equal(coin,d['coin'])
        perm,branch,i=np.indices((6,7,64)).reshape(3,-1)
        ctx=np.ones((12,len(i)));ctx[6:9,branch>0]=-1;ctx[9:,(branch>0)&(branch<4)]=-1
        live=PERM[perm,np.where(ctx<0,(branch-1)%3,0)]
        assert np.array_equal(live,d['live'])
        rng0=np.random.default_rng([2026123040,5,b])
        ids=rng0.integers(48,size=64);first=rng0.integers(2,size=64)
        assert np.array_equal(first,d['first']) and np.array_equal(ids,d['ids'])
        slots=np.where(ctx>0,first[i],1-first[i])
        for a,s,lex in [*((a,s,l) for a,s in weights for l in LEX),*((r,0,'ref') for r in REFS)]:
            z=d[lex+name(a,s) if s else a].reshape(12,-1);chosen=z%4
            logical=PERM.argsort(1)[perm,chosen]
            good=(chosen==live)|(coin[np.arange(12)[:,None],i,logical]==1)
            assert (good==(z<4)).all()
            if s:assert (decode(a,restore(a,weights[a,s]),slots,z,tags(ids[i],lex)).argmax(2)==chosen).all()
            if a.startswith('bayes'):
                for t in range(12):
                    include=ctx[:t]==ctx[t]
                    if t>=9 and a=='bayesWipe':include[:6,branch>=4]=False
                    w=np.stack([np.where(((z[:t]==j+4)&include).any(0),0.,2.**((z[:t]==j)&include).sum(0)) for j in range(3)],axis=1)
                    assert (chosen[t]==w.argmax(1)).all()
                    assert np.array_equal(w/w.sum(1,keepdims=True),d['post'+a][t,np.arange(len(i)),(ctx[t]<0).astype(int)])
            hh=chosen==live
            r=table[a,lex,s,b]
            for label,y in [('AAA',hh[9:,branch==0]),('ABB',hh[10:,(branch>=1)&(branch<=3)]),('ABA',hh[9,branch>=4]),
                            ('ABBchange',hh[10:,(branch==2)|(branch==3)]),('ABAchange',hh[9,branch>=5])]:
                assert float(r[label])==y.mean()
            total+=z.size
    print('native positions including references',total,flush=True)
if __name__=='__main__':
    check();w=training();diagnostics(w);native(w)
    print('OK')
