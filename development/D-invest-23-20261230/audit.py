"""Saved evidence audit with alternate state reconstruction and arithmetic."""
from analyze import *
import json,gzip,ctypes as ct
from math import comb
from fractions import Fraction as Q
LIB=ct.CDLL(str(Path('../audit23/check.so').resolve()))
LIB.score.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
LIB.score.restype=None
def check_values(gaps,truth):
    a=np.ascontiguousarray(gaps,dtype='u1').reshape(-1,200)
    pmf=np.array([[comb(8,k)*v**k*(10-v)**(8-k)/1e8 for k in range(9)] for v in [5,7]])
    out=np.empty((len(a),3));LIB.score(a.ctypes.data,len(a),pmf.ctypes.data,out.ctypes.data)
    err=np.max(abs(out-np.array(truth).reshape(-1,3)))
    assert err<1e-10
    return err
def verify_tape(g,k,bits):
    packed=bits[:,0,0]
    assert not bits[:,0,1].any()
    n,m=k.shape[:2];assert k.max()<=8 and k.min()>=0 and (g[:,1,99]>128).all()
    ii,ss,t=np.nonzero(np.unpackbits(packed,axis=-1))
    seq=ii*m+ss
    begin=np.r_[True,seq[:-1]!=seq[1:]]
    assert begin.sum()==n*m
    last=np.where(begin,-1,np.roll(t,1))
    recent=np.where(begin,9,np.roll(k[ii,ss,t],1)).astype(int)
    older=np.where(begin,9,np.roll(recent,1))
    assert np.array_equal(t-last,g[ii,0,10*recent+older])
    end=np.r_[begin[1:],True]
    assert np.all(t[end]+g[ii[end],0,10*k[ii[end],ss[end],t[end]].astype(int)+recent[end]]>=128)
    a=np.zeros((n,1,2,m,4,2),'i2')
    np.add.at(a[:,0,0,:,:,0],(ii,ss,t//32),5*k[ii,ss,t].astype(int)-22)
    np.add.at(a[:,0,0,:,:,1],(ii,ss,t//32),1)
    return a
def eq(x,y):
    np.testing.assert_allclose(x,y,atol=2e-14,rtol=0)
def replay(z,ev,locks,ids,si,s,mode):
    n=len(ids);ix=np.arange(n);pre=f'{s}_{mode}_'
    V=ev['V'][si];F=ev['F']
    eq(score(read(f'A{s}'),F[...,:33]),V)
    paid=np.zeros_like(ids);alive=np.ones_like(ids,bool);decision=np.full(n,4)
    start=V[0,ids]
    for t in range(9):
        v=V[paid,ids]
        assert np.array_equal(np.unpackbits(locks[pre+'mask'][:,t],axis=1)[:,:63],alive)
        valid=alive&((paid>0)|(t==0))&(v>0)
        if not t%2:
            c=np.column_stack([np.zeros(n),np.where(valid,v,-np.inf)]).argmax(1)-1
            assert np.array_equal(c,locks[pre+'cand'][:,t//2])
            if t==8:
                assert np.array_equal(c,locks[pre+'final'])
                break
            order=np.sort(np.where(valid,v,0),axis=1)
            h=np.maximum(c,0);d=paid[ix,h];i=ids[ix,h]
            X=np.column_stack([order[:,-1],order[:,-1]-order[:,-2],valid.sum(1),
                (paid>0).sum(1),d,start[ix,h],start.mean(1),start.std(1),
                np.where(paid>0,-np.inf,start).max(1),F[d,i,33:]])
            eq(X,locks[pre+'X'][:,t//2])
            y=score(read(f'R{s}_{t}'),X)
            eq(y,locks[pre+'preds'][:,t//2])
            decision[(decision==4)&(c>=0)&(y>0)]=t//2
        if mode=='N':
            alt=np.where((paid>0)&alive,np.maximum(v,0),0)
            order=np.sort(alt,axis=1)
            m=np.where(alt==order[:,[-1]],order[:,[-2]],order[:,[-1]])
            x=np.concatenate([np.stack([v,m,v-m,abs(v-m),1/(10+5*paid),paid==0],-1),F[paid,ids,33:]],-1)
            priority=score(read(f'G{s}'),x)
            eq(priority,locks[pre+'priority'][:,t])
        else:priority=v
        pick=np.where(alive,priority,-np.inf).argmax(1)
        assert np.array_equal(pick,locks[pre+'pick'][:,t])
        paid[ix,pick]+=1
        after=V[paid[ix,pick],ids[ix,pick]]
        eq(after,locks[pre+'received'][:,t])
        alive[ix,pick]=after>0
    assert np.array_equal(decision,locks[pre+'decision'])
    if mode=='N':assert np.array_equal(decision[(ix-2)%n],locks[pre+'shuffle'])
def main():
    check_lock();seen=previous();errors=[];count=0;fresh_count=0;keys=set()
    with gzip.open('results/trials.csv.gz','rt') as f:trial=list(csv.DictReader(f))
    for b in BLOCK:
        z=read(f'bank{b}');ev=read(f'evidence{b}');g=z['gaps'][:,0]
        locks=read(f'lock{b}');fresh=read(f'fresh{b}');goals=truth(b)
        for x in read(f'genes{b}')['x'].reshape(-1,7):
            sig0=sig(x);assert sig0 not in seen;seen.add(sig0);count+=1
        for t in range(0,len(g),64):
            d=lut(z['weights'][t:t+64])>0
            assert np.array_equal(g[t:t+64],np.where(d.any(3),d.argmax(3)+1,129))
        errors.append(check_values(g,goals))
        base=verify_tape(g,z['k'],z['bits'])
        total=base[...,0].sum((1,2,3,4))
        ver=[];index=fresh['idx'];fresh_count+=len(index)
        assert np.array_equal(index,np.unique(index))
        for t in range(9):
            if t:
                base=np.concatenate([base,verify_tape(g,ev['k'][t-1],ev['bits'][t-1])],3)
                ver.append(verify_tape(g[index],fresh['k'][t-1],fresh['bits'][t-1]))
                if t%2==0:eq(features(np.concatenate(ver,3))[:,0],fresh['f'][t//2-1])
            eq(inputs(base)[:,0],ev['F'][t])
        a=z['ids63'];ids=a.reshape(-1,63)
        assert (total[a]<0).all() and np.array_equal(total[a[:,0]],total[a[:,1]])
        assert np.array_equal(a[:,0]!=a[:,1],np.arange(63)==z['target63'][:,None])
        goal=z['target63'].repeat(2);plus=z['plus63'].ravel()
        expected=(np.arange(63)==goal[:,None])&plus[:,None].astype(bool)
        assert np.array_equal(np.sign(np.array([float(v[0]) for v in goals]))[ids],np.where(expected,1,-1))
        for si,s in enumerate(SEEDS):
            for m in ['N','Greedy']:replay(z,ev,locks,ids,si,s,m)
            eq(score(read(f'A{s}'),fresh['f']),fresh['A'][si])
        for r in trial:
            if int(r['block'])!=b:continue
            i=int(r['row']);s=int(r['seed']);m=r['policy'];key=(b,i,s,m)
            assert m in MODES and key not in keys;keys.add(key)
            pre=f"{s}_"+('Greedy_' if m.startswith('Greedy') else 'N_')
            if m=='Zero':c=-1;cost=0;spent=0;rem=0
            else:
                cost=.005
                if m.startswith('N'):rem=int(m[1:])
                elif m=='Greedy0':rem=0
                else:rem=40-10*locks[pre+'decision'][(i-2 if m=='Shuffle' else i)%len(ids)]
                spent=40-rem;c=locks[pre+'cand'][i,spent//10]
            cid=ids[i,c] if c>=0 else -1
            used=rem if c>=0 and m!='Bypass' else 0
            assert [int(r[k]) for k in ('candidate','reserve','used','search','plus','target')]==[cid,rem,used,spent,plus[i],goal[i]]
            assert used+spent<=40
            take=c>=0
            if used:
                j=np.flatnonzero(index==cid).item()
                p=fresh['A'][SEEDS.index(s),used//10-1,j]
                assert p==float(r['fresh']);take=p>0
            value=float(goals[cid][0]) if take else 0
            assert int(r['accept'])==take and int(r['found'])==(value>0) and int(r['wrong'])==(value<0)
            assert abs(float(r['net'])-value+cost)<1e-14
    assert len(keys)==len(MODES)*len(SEEDS)*sum(len(read(f'bank{b}')['ids63'])*2 for b in BLOCK)
    for r in rows('summary'):
        a=[x for x in trial if x['policy']==r['policy']]
        for field,k,subset in [('net','net',None),('hit','found','1'),('false','wrong','0'),('used','used',None)]:
            eq(float(r[field]),np.mean([np.mean([float(x[k]) for x in a if int(x['block'])==b and (subset is None or x['plus']==subset)]) for b in BLOCK]))
    print('OK signatures',count,'independent tapes for nominees',fresh_count,'decision rows',len(keys),'max C++ abs deviation',max(errors))
if __name__=='__main__':main()
