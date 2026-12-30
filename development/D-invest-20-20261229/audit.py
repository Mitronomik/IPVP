"""Saved evidence audit with alternate state reconstruction and arithmetic."""
from net import *
import json,gzip,ctypes as ct
from math import comb
from fractions import Fraction as Q
from screen import seen_train
from analysis import POL
LIB=ct.CDLL('/tmp/ipvp20.so')
LIB.score.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
LIB.score.restype=None
def check_values(gaps,truth):
    a=np.ascontiguousarray(gaps,dtype='u1').reshape(-1,200)
    pmf=np.array([[comb(8,k)*v**k*(10-v)**(8-k)/1e8 for k in range(9)] for v in [5,7]])
    out=np.empty((len(a),3));LIB.score(a.ctypes.data,len(a),pmf.ctypes.data,out.ctypes.data)
    err=np.max(abs(out-np.array(truth).reshape(-1,3)))
    assert err<1e-10
    return err
def check_choices(gaps,k,p):
    # Reconstruct using last purchase and state instead of the native scheduler.
    n,c=gaps.shape[:2];m=k.shape[1];t=np.arange(n)[:,None,None];idx=np.arange(c)[None,:,None]
    for ch in range(2):
        recent=np.full((n,c,m),9,'i2');old=recent.copy();last=np.full_like(old,-1)
        bits=np.unpackbits(p[:,:,ch],axis=-1)
        for j in range(128):
            choose=(j-last)==gaps[t,idx,ch,recent*10+old]
            assert np.array_equal(choose,bits[...,j])
            last[choose]=j
            if ch==0:
                old=np.where(choose,recent,old)
                recent=np.where(choose,k[:,None,:,j],recent)
def main():
    seen=seen_train()
    allrows={(int(r['block']),int(r['panel']),int(r['seed'])):r for r in rows('decisions')}
    errors=[];blocked=0
    for b in TEST:
        init=read('screen'+str(b));pl=read('plan'+str(b));d=read('duel'+str(b))
        for x in init['genes'].reshape(-1,7):
            ss=sig(x);assert ss not in seen;seen.add(ss)
        with gzip.open(f'raw/values{b}.json.gz','rt') as f:
            val=[[[Q(*map(int,y)) for y in item] for item in panel] for panel in json.load(f)]
        errors.append(check_values(init['gaps'],[[[float(y) for y in item] for item in panel] for panel in val]))
        for source in [init,d]:check_choices(init['gaps'],source['k'],source['bits'])
        p0=gather(init['k'],init['bits']);p1=gather(d['k'],d['bits'])
        # Auxiliary scorer can predict only from initial data and the two permitted rows.
        pay0=rawtotal(p0)
        for j,s in enumerate(SEEDS):
            model=read(f'A{s}');gate=read(f'G{s}')
            plan=offer(p0,model,gate)
            for k,v in plan.items():assert np.array_equal(v,pl[k][j])
            assert int(pl['shuffled'][j].sum())==int(pl['ask'][j].sum())
            ix=np.arange(len(p0))
            new=score(model,features(np.concatenate([p0,p1],3)))
            duplicate=score(model,features(np.tile(p0,(1,1,1,5,1,1))))
            combined=pay0+rawtotal(p1)
            for t,values in enumerate(val):
                r=allrows[b,t,s]
                l=int(np.argmax(pay0[t]));cand=np.flatnonzero(pay0[t]<pay0[t,l])
                c=max(cand,key=lambda i:plan['pred'][t,i]) if len(cand) else l
                runner=max(cand,key=lambda i:pay0[t,i]) if len(cand) else l
                assert (c,runner)==(int(r['challenger_id']),int(r['runner_candidate_id']))
                q=int(plan['ask'][t]);im=int(plan['immediate'][t])
                if q:assert np.array_equal(pl['saved'][j,t],init['weights'][t,c])
                else:blocked+=1
                for a in POL:
                    other={'runner':runner,'classic':runner,'random':int(pl['random'][j,t])}.get(a,c)
                    active={'leader':0,'immediate':0,'classic':int(len(cand)>0),'always':int(len(cand)>0),
                           'shuffle':int(pl['shuffled'][j,t])}.get(a,q)
                    scores={'repeat':duplicate,'classic':combined}.get(a,new)
                    chosen=(other if scores[t,other]>scores[t,l] else l) if active else (l if a in ('leader','classic') else im)
                    assert chosen==int(r[a+'_id'])==int(d[a][j,t])
                    assert float(values[chosen][0]-Q(active,200))==float(r[a+'_net'])
                rescue=bool(q and im==l and new[t,c]>new[t,l] and values[c][0]>max(0,values[l][0]) and duplicate[t,c]<=duplicate[t,l])
                assert int(rescue)==int(r['rescued'])
    print('Main 3456 policies, 2880 decisions, all nine routes and rescue flags OK. Max J/O/Z deviation',max(errors),'skips',blocked)
    for k in [1,2]:
        y=[]
        for j in range(16):
            z=read(f'train{k}_{j:02}')
            for stream in (2,3,4):
                ar=z[f's{stream}_bits'];w=z[f's{stream}_k']
                assert not ar[:,:,1].any()
                assert np.all((w>=0)&(w<=8))
                if stream==4:y.append(money(gather(w,ar)))
        y=np.concatenate(y)
        for s in SEEDS:
            if k==1:
                assert np.isclose(read('A'+str(s))['mean'],y.mean())
            else:
                teacher=read(f'teacher{s}')
                assert np.array_equal(y,teacher['y'])
                assert np.isclose(read('G'+str(s))['mean'],teacher['gain'][teacher['ok']].mean())
    print('Training future payments, model target means and behavioral disjointness OK')
if __name__=='__main__':main()
