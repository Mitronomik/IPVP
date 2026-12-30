"""Saved-run cross-check using an alternative recurrent and input calculation."""
from model import *
import json
def route(w,x,h):
    g=np.concatenate((x,h),1)@w[:576].reshape(24,24)+w[576:600]
    z,r=np.split(.5+.5*np.tanh(g/2),2,axis=1)
    cand=np.concatenate((x,h*r),1)@w[600:888].reshape(24,12)+w[888:900]
    h=h*(1-z)+z*np.tanh(cand)
    return h,h@w[900:948].reshape(12,4)+w[948:]
from trials import key,networks,REFS
def trace(w,arm,code,ctx,mode='own'):
    n=ctx.shape[1];h=np.zeros((n,12));ix=np.arange(n);v=[]
    for t in range(len(ctx)):
        x=np.zeros((n,12))
        if mode=='reset' and t==9:h.fill(0)
        if t:
            x[ix,code[t-1]%4]=1
            x[:,3]=np.where(code[t-1]>3,-1,1)
        if arm=='MS':
            for k in range(3):
                if not ((mode=='erase' and t>=6) or (mode=='late' and t==9)):
                    x[:,5+k]=(code[:min(t,6)]==k+4).any(0)
                x[:,8+k]=(code[6:t]==k+4).any(0)
        if t>=6:
            x[:,4]=1;x[:,11]=ctx[t]
        h,y=route(w,x,h);v.append(y[:,:3])
    return np.array(v)
def training():
    fits={(a,m,s):read('fit'+key(a,m,s)) for a,m,s in networks()}
    counts=[];total=0
    for (_,_,s),z in fits.items():
        assert z['path'].shape==(25,952) and np.isfinite(z['path']).all()
        assert np.array_equal(flat(init(s)),z['path'][0])
    for j in range(480):
        rng0=np.random.default_rng([2026123038,3,j+1])
        k,b,r,q=rng0.integers(3,size=(4,128),dtype='i1')
        coins=rng0.integers(2,size=(12,128,3),dtype='i1')
        order=PERM[rng0.integers(6,size=64)]
        err=rng0.integers(2,size=(64,3))
        b2=b.copy();b2[:64]=(q[:64]+np.array([0,0,0,0,1,2])[rng0.integers(6,size=64)])%3
        counts.append([j+1,*np.bincount(r[:64],minlength=3),*np.bincount(r[64:],minlength=3)])
        for (_,m,_),z in fits.items():
            code=z['selected'][j];act=code%4
            assert act.max()<3
            new=b2 if m=='Conflict' else b
            live=np.repeat(np.stack([k,k,np.where(r==0,k,new),np.where(r==1,new,k)]),3,axis=0)
            good=(live==act)|(np.take_along_axis(coins,act[...,None],axis=-1)[...,0]==1)
            if m!='Free':
                assert (act[:6,:64]==np.vstack([order.T,order.T])).all() and (act[6:8,:64]==q[:64]).all()
            if m=='Conflict':
                good[:8,:64]=True
                for a in range(3):
                    i=np.where(k[:64]!=a)[0]
                    good[(order[i]==a).argmax(1)+err[i,a]*3,i]=False
            assert np.array_equal(code<4,good)
            assert np.allclose(z['stats'][j,-2:],[2*good.mean()-1,(act==live).mean()],atol=1e-14,rtol=0)
            total+=code.size
    write('training_routes',[dict(zip(['batch','firstAAA','firstABB','firstABA','restAAA','restABB','restABA'],r)) for r in counts])
    print('training positions',total,'route counts per tape',np.sum(counts,0)[1:],flush=True)
    return {k:z['path'][-1] for k,z in fits.items()}
def diagnostics(weights):
    g=read('grid');idx=g['index'];q=g['unique'][:,6];k=g['k'];u=g['unique'][:,:6]
    assert np.array_equal(u[idx],g['code']) and (q[idx]==g['q']).all()
    for i in range(3):
        assert ((u%4==i).sum(1)==2).all() and ((u[idx]==4+i).sum(1)==(k!=i)).all()
    assert (np.bincount(idx)==2).all() and (k.reshape(-1,3)==np.arange(3)).all()
    assert (g['q'].reshape(-1,3)==g['q'].reshape(-1,3)[:,:1]).all()
    assert np.array_equal(g['code']%4,g['order'].repeat(72,axis=0))
    keep=~g['seen'].repeat(72)
    table={(r['arm'],r['mode'],int(r['seed'])):r for r in rows('diagnostic') if r['order']=='other'}
    err=0.;num=0
    for (a,m,s),w in weights.items():
        data=read('probe'+key(a,m,s));row=table[a,m,s];joint=[]
        for name,value in data.items():
            gap=2 if name in ('G','B') or name.startswith('errB') else 3
            if name in ('Stay1','Return1','Stay5','Return5'):gap=int(name[-1])
            tail=[q]*gap
            if name.startswith('err'):
                offset=int(name[-1])
                tail[:2]=[4+(q+offset)%3,4+(q+3-offset)%3]
            code=np.vstack([u.T,*tail])
            ctx=np.ones((len(code)+1,len(q)))
            if name!='G':ctx[6:]=-1
            old=name.startswith(('Return','errReturn')) or name in ('reset','late','erase','G')
            if old:ctx[-1]=1
            logits=trace(w,a,code,ctx,name)[-1]
            err=max(err,abs(value-logits).max());num+=len(q)
            assert (logits.argmax(1)==value.argmax(1)).all()
            hit=logits.argmax(1)[idx]==(k if old else g['q'])
            if name in ('G','B','Stay','Return'):joint.append(hit)
            assert float(row[name])==hit[keep].reshape(-1,3).all(1).mean()
            assert float(row['single_'+name])==hit[keep].mean()
        assert float(row['Joint'])==np.stack(joint)[:,keep].reshape(4,-1,3).all((0,2)).mean()
    print('controlled logits vectors',num,'max difference',err,flush=True)
    assert err<1e-10
def native(weights):
    total=0
    table={(r['arm'],r['mode'],int(r['seed']),int(r['block'])):r for r in rows('natural')}
    for b in BLOCKS:
        d=read('native'+str(b));coin=np.random.default_rng([2026123038,4,b]).integers(2,size=(12,64,3),dtype='i1')
        assert np.array_equal(coin,d['coin'])
        perm,branch,i=np.indices((6,7,64)).reshape(3,-1)
        ctx=np.ones((12,len(i)));ctx[6:9,branch>0]=-1;ctx[9:,(branch>0)&(branch<4)]=-1
        live=PERM[perm,np.where(ctx<0,(branch-1)%3,0)]
        assert np.array_equal(live,d['live'])
        for a,m,s in [*weights,*[(r,'ref',0) for r in REFS]]:
            z=d[key(a,m,s) if s else a].reshape(12,-1);chosen=z%4
            logical=PERM.argsort(1)[perm,chosen]
            good=(chosen==live)|(coin[np.arange(12)[:,None],i,logical]==1)
            assert (good==(z<4)).all()
            if s:assert (trace(weights[a,m,s],a,z,ctx).argmax(2)==chosen).all()
            if a.startswith('bayes'):
                for t in range(12):
                    include=ctx[:t]==ctx[t]
                    if t>=9 and a=='bayesWipe':include[:6,branch>=4]=False
                    w=np.stack([np.where(((z[:t]==j+4)&include).any(0),0.,2.**((z[:t]==j)&include).sum(0)) for j in range(3)],axis=1)
                    assert (chosen[t]==w.argmax(1)).all()
                    assert np.array_equal(w/w.sum(1,keepdims=True),d['post'+a][t,np.arange(len(i)),(ctx[t]<0).astype(int)])
            hh=chosen==live
            r=table[a,m,s,b]
            for label,y in [('AAA',hh[9:,branch==0]),('ABB',hh[10:,(branch>=1)&(branch<=3)]),('ABA',hh[9,branch>=4])]:
                assert float(r[label])==y.mean()
            total+=z.size
    print('native positions including references',total,flush=True)
if __name__=='__main__':
    check();w=training();diagnostics(w);native(w)
    print('OK')
