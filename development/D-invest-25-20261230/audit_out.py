"""Reconstruct signals and decisions using saved observations, alternative indexing and payoff arithmetic."""
from audit import *
def verify():
    check_lock()
    seen=previous();errors=[];count=0;n=0;slots=0;mix=[]
    for b in BLOCK:
        z=read(f'bank{b}');g=z['gaps'][:,0]
        real=truth(b)
        for x in read(f'genes{b}')['x'].reshape(-1,7):
            sig0=sig(x);assert sig0 not in seen;seen.add(sig0);count+=1
        for t in range(0,len(g),64):
            d=lut(z['weights'][t:t+64])>0
            assert np.array_equal(g[t:t+64],np.where(d.any(3),d.argmax(3)+1,129))
        errors.append(check_values(g,real))
        base=verify_tape(g,z['k'],z['bits'])
        a=z['ids63'];ids=a.reshape(-1,63)
        total=base[...,0].sum((1,2,3,4))
        assert (total[a]<0).all() and np.array_equal(total[a[:,0]],total[a[:,1]])
        assert np.array_equal(a[:,0]!=a[:,1],np.arange(63)==z['target63'][:,None])
        j=np.array([float(w[0]) for w in real])
        assert (np.sum(j[ids]>0,1)==z['plus63'].ravel()).all()
        f=inputs(base)[:,0]
        h=read(f'lock{b}');o=read(f'out{b}');q=tape(b,z['gaps'])
        n+=len(q['idx'])
        assert np.array_equal(np.unique(h['who']),q['idx'])
        for si,s in enumerate(SEEDS):
            v=score(read(f'A{s}'),f[:,:33])
            w=np.array([sorted(row,key=lambda i:-v[i])[:2] for row in ids])
            assert np.array_equal(w,h['who'][si])
            eq(o['j'][si],j[w])
            raw=np.concatenate([v[w][...,None],np.broadcast_to([0,1],w.shape)[...,None],f[w][...,33:],f[w][...,3:6]],-1)
            eq(raw,h['x'][si])
            for ci,price in enumerate([(4,1),(1,4),(1,1),(4,4)]):
                c=np.broadcast_to(price,w.shape)
                l=np.maximum(0,score(read(f'L{s}'),cat(raw,(c==4).astype(float))))
                eq(l,h['loss'][si,ci])
                short,long=[score(read(f'V{size}_{s}'),cat(raw,l)) for size in (10,30)]
                left=long[:,0]+short[:,1];right=long[:,1]+short[:,0]
                first=np.where(np.maximum(left,right)<=0,20,np.where(left>right,30,10))
                amt=np.column_stack([first,40-first])
                assert np.array_equal(amt,h['budget'][si,ci])
                signals=np.concatenate([raw,l[...,None],amt[...,None]*.1,(c==4)[...,None]],axis=-1)
                eq(signals,h['pre'][si,ci])
                entry=[]
                for di,kind in enumerate('AB'):
                    e=score(read(f'E{kind}{s}'),signals)
                    eq(e,h['predicted'][si,di,ci])
                    entry.append(e.sum(1)>2*COST)
                    assert np.array_equal(entry[-1],h['entry'][si,di,ci])
                fresh=np.zeros((len(w),8,2))
                for slot in (0,1):
                    for z,size in enumerate((10,20,30)):
                        use=amt[:,slot]==size
                        pos=np.searchsorted(q['idx'],w[use,slot])
                        fresh[use,:,slot]=q['a'][si,z][:,pos].T
                eq(fresh,o['a'][si,ci])
                post=[]
                for bit in (0,1):
                    x=np.stack(np.broadcast_arrays(fresh,amt[:,None,:]/10,bit),axis=3)
                    post.append(score(read(f'B{s}'),x))
                    eq(post[-1],o['bb'][si,bit,ci])
                yes=np.where(c[:,None,:]==4,post[1],post[0])>0
                flip=np.where(c[:,None,:]==4,post[0],post[1])>0
                pays=np.where(j[w]>0,j[w],j[w]*c)
                a=fresh>0;miss=np.zeros_like(a)
                for m,rule in enumerate((a,a,yes,yes,post[0]>0,post[1]>0,flip,miss)):
                    buy={1:entry[0],3:entry[1],7:np.zeros(len(w),bool)}.get(m,np.ones(len(w),bool))
                    assert np.array_equal(buy,o['buy'][si,m,ci])
                    take=buy[:,None,None]&rule
                    assert np.array_equal(take,o['take'][si,m,ci])
                    net=(take*pays[:,None,:]).sum(2)*.5-buy[:,None]*.005
                    eq(net,o['net'][si,m,ci])
                    slots+=take.size
                    if m in (0,2):
                        pay=net.mean(1)
                        gate=entry[m//2]
                        counterfactual=avg([avg(pay*np.roll(gate,jj)) for jj in range(len(pay))])
                        mix.append((b,s,ci,'AB'[m//2],counterfactual))
    tab={(int(r['block']),int(r['seed']),['41','14','11','44'].index(r['world']),r['kind']):r for r in rows('refusals')}
    for b,s,ci,k,m in mix:
        r=tab[b,s,ci,k]
        eq(m,float(r['mix']))
        eq(float(r['saved'])-float(r['missed']),float(r['gate'])-float(r['force']))
    print('OK signatures',count,'max C++ deviation',max(errors),'nominees',n,'finalist decisions',slots,'permutation cells',len(mix))
if __name__=='__main__':verify()
