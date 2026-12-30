from audit import *
from play import *
def verify():
    seal();seen=previous();errors=[];count=0;n=0;slots=0;checks=0
    for b in BLOCK:
        z=read(f'bank{b}');g=z['gaps'][:,0];real=truth(b)
        for x in read(f'genes{b}')['x'].reshape(-1,7):
            assert sig(x) not in seen;seen.add(sig(x));count+=1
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
        h=read(f'lock{b}');o=read(f'out{b}');q=tape(b,z['gaps']);d=read(f'play{b}')
        n+=len(q['idx'])
        assert np.array_equal(np.unique(h['who']),q['idx'])
        for si,s in enumerate(SEEDS):
            v=score(read(f'A{s}'),f[:,:33])
            w=np.array([sorted(row,key=lambda i:-v[i])[:2] for row in ids])
            assert np.array_equal(w,h['who'][si])
            eq(o['j'][si],j[w])
            raw=np.concatenate([v[w][...,None],np.broadcast_to([0,1],w.shape)[...,None],f[w][...,33:],f[w][...,3:6]],-1)
            for ci,price in enumerate([(4,1),(1,4)]):
                c=np.broadcast_to(price,w.shape)
                l=np.maximum(0,score(read(f'L{s}'),cat(raw,(c==4).astype(float))))
                short,long=[score(read(f'V{size}_{s}'),cat(raw,l)) for size in (10,30)]
                left=long[:,0]+short[:,1];right=long[:,1]+short[:,0]
                first=np.where(np.maximum(left,right)<=0,20,np.where(left>right,30,10))
                amt=np.column_stack([first,40-first])
                assert np.array_equal(amt,h['budget'][si,ci])
                order=[1,0] if ci==0 else [0,1]
                x=np.column_stack([np.column_stack([raw[:,slot,2:],c[:,slot]==4]) for slot in order])
                eq(x,h['x'][si,ci]);eq(score(read(f'Own{s}'),x),h['prior'][si,ci])
                fresh=np.zeros((len(w),16,2))
                for slot in (0,1):
                    for z0,size in enumerate((10,20,30)):
                        use=amt[:,slot]==size
                        pos=np.searchsorted(q['idx'],w[use,slot])
                        fresh[use,:,slot]=q['a'][si,z0][:,pos].T
                eq(fresh,o['a'][si,ci])
                bb=score(read(f'B{s}'),np.stack(np.broadcast_arrays(fresh,amt[:,None,:]/10,c[:,None,:]==4),axis=3))
                eq(bb,o['post'][si,ci])
                pays=j[w]*np.where(j[w]<0,c,1)
                potential=((bb>0)*pays[:,None,:]).sum(2)*.5-.005
                eq(potential,o['potential'][si,ci])
            a0,coin,y,ref=bundle(b,si)
            for T in (2,4):
                for name in METHODS:
                    get=lambda k:d[f'{s}_{T}_{name}_{k}']
                    picked=get('pick');rewards=get('reward')
                    assert (picked.sum(2)==8).all() and np.array_equal(picked,np.isfinite(rewards))
                    for u in range(12):
                        ci=u//6;side=u%6//3;rep=u%3
                        assert np.array_equal(h['initial'][si,ci,side],picked[u,0])
                        eq(a0[u],h['prior'][si,ci,side::2])
                        for t in range(T):
                            m=picked[u,t];vals=o['potential'][si,ci,side::2,4*rep+t]
                            eq(vals[m],rewards[u,t,m]);slots+=8
                            assert get('new')[u,t]==np.sum(m&~picked[u,:t].any(0))
                    yoke=d[f'{s}_{T}_Native_new']
                    if name.startswith('Yoke'):assert np.array_equal(get('new')[:,:-1],yoke[:,:-1])
                    if T==2 and name in ('Native','ShortClock'):assert np.array_equal(picked,d[f'{s}_2_Native_pick'])
                    # Replay decisions from purchased receipts only. All other outcomes are NaN.
                    replay=play(a0,weights27(s,name),T,name,coin,lambda t,m:rewards[:,t][m],yoke)
                    for key,vv in replay.items():assert vv.tobytes()==get(key).tobytes()
                    checks+=len(picked)
    print('OK signatures',count,'max C++ deviation',max(errors),'nominees',n,'episodes',checks,'payments',slots)
if __name__=='__main__':verify()
