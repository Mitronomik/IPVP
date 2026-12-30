"""Independent checks for D-temporal-03. No experiment imports, NumPy forward pass."""
import csv
from pathlib import Path
import numpy as np


def read(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def probe(model,p,a,y):
    # Reconstruct a score per valid position from the recorded prefix only.
    n,t=a.shape
    index=np.arange(p)
    def memory(k):
        count=np.zeros((n,p),int)
        yes=np.zeros_like(count)
        last=np.full_like(count,k+1)
        for j in range(1,k+1):
            where=a[:,[-j]]==index
            count+=where
            yes+=where & (y[:,[-j]]==1)
            last=np.minimum(last,np.where(where,j,k+1))
        z=yes*np.log(.8/.03)+(count-yes)*np.log(.2/.97)
        score=np.exp(z-z.max(1,keepdims=True))
        score/=score.sum(1,keepdims=True)
        picked=np.where(z==z.max(1,keepdims=True),-last,k+2).argmin(1)
        return picked,score,yes,count-yes,last
    l,u,plus,minus,age=memory(t)
    r,v,*_=memory(min(3,t))
    is_l=l[:,None]==index
    is_r=r[:,None]==index
    x=np.zeros((n,p,29),float)
    x[:,:,:11]=np.stack(np.broadcast_arrays(
        u,v,plus/8,minus/5,age/8,is_l,is_r,u.max(1,keepdims=True),v.max(1,keepdims=True),
        (l==r)[:,None],np.full((n,1),1/p)),axis=-1)
    for j in range(1,min(6,t)+1):
        col=11+(j-1)*3
        x[:,:,col]=a[:,[-j]]==index
        x[:,:,col+1]=y[:,[-j]]
        x[:,:,col+2]=x[:,:,col]*x[:,:,col+1]
    h=x.astype('float32').astype(float)
    for j in (0,2,4):
        h=h@model[f'model_{j}.weight'].astype(float).T + model[f'model_{j}.bias']
        if j<4:
            h=np.tanh(h)
    return h[...,0],l,r,np.where(is_l|is_r,h[...,0],-np.inf)


def gap(z,index):
    return float((z.max(1)-z[np.arange(len(z)),index]).max())


def audit(d,m,p,seed):
    trace=d['trace']
    pos,bit=trace%8,trace//8
    assert pos.max()<p and len(trace)==8
    n=len(d['old'])
    assert n==512 and (d['new']!=d['old']).all()
    step=np.arange(16)
    s=d['onset'].astype(int)
    q=np.where(step>=s[:,None],d['new'][:,None],d['old'][:,None])
    assert np.array_equal(q,d['truth'][1])
    assert np.array_equal(q,d['truth'][3])
    assert (d['truth'][0]==d['old'][:,None]).all()
    assert np.array_equal(d['truth'][0],d['truth'][2])
    bits=np.unpackbits(d['bits'][...,None],axis=-1)[...,:p]
    assert (bits[2:,np.arange(n),s]==0).all()
    assert np.array_equal(np.take_along_axis(bits[None],pos[...,None],-1)[...,0],bit)
    for w in (0,2):
        equal=np.cumsum(bit[:,w]!=bit[:,w+1],axis=2)==0
        assert np.all((pos[:,w, :,1:]==pos[:,w+1,:,1:])[equal[:,:,:-1]])
    l,r,best=d['memory']%8,d['memory']//8%8,d['memory']//64
    bound=0.
    # Reference forward pass for unrestricted and restricted network on their own histories.
    for i in (0,1):
        for t in range(16):
            raw,ll,rr,mask=probe(m,p,pos[i].reshape(n*4,16)[:,:t],bit[i].reshape(n*4,16)[:,:t])
            if i==0:
                np.testing.assert_array_equal(l[...,t].ravel(),ll)
                np.testing.assert_array_equal(r[...,t].ravel(),rr)
                bound=max(bound,gap(mask,best[...,t].ravel()))
            bound=max(bound,gap(mask if i else raw,pos[i,...,t].ravel()))
    outside=(pos[0]!=l)&(pos[0]!=r)
    wrong=(l!=d['truth'])&(r!=d['truth'])
    eligible=[]
    obs=[]
    for j,t in enumerate(s):
        idx=next((k for k in range(t,t+4) if outside[1,j,k]),-1)
        assert idx==d['at'][j]
        if idx<0:
            assert d['donor'][j]==-1 and np.all(d['shadow'][:,j]==255)
            continue
        eligible.append(j)
        obs.append(pos[0,1,j,idx+1:idx+3]==d['new'][j])
        data=d['shadow'][:,j]
        assert data[0,0]%8==pos[0,1,j,idx]
        assert data[1,0]%8==best[1,j,idx]
        assert data[1,0]//8==bits[1,j,idx,best[1,j,idx]]
        for k in (1,2):
            assert (data[:,k]//8==bits[1,j,idx+k,data[:,k]%8]).all()
    rows=np.array(eligible,int)
    donor=np.roll(rows,1)
    np.testing.assert_array_equal(d['donor'][rows],donor)
    q=d['shadow'][:,rows]
    np.testing.assert_array_equal(q[0,:,0]//8,bit[0,1,donor,d['at'][donor]])
    for idx in set(d['at'][rows]):
        js=np.flatnonzero(d['at']==idx)
        for arm in (0,1):
            z=trace[0,1,js].copy()
            z[:,idx:idx+3]=d['shadow'][arm,js]
            for t in (idx+1,idx+2):
                raw=probe(m,p,z[:,:t]%8,z[:,:t]//8)[0]
                bound=max(bound,gap(raw,z[:,t]%8))
    assert bound<1e-5, bound
    sl=step-s[:,None]
    inc=(sl>=0)&(sl<6)
    count=lambda b:int((b[:2]&inc).sum())
    a=pos[:,:,:, :]==d['truth']
    hit=(a&inc).sum(axis=(2,3))
    shadow=np.vstack([np.asarray(obs).mean(1), (q[:,:,1:]%8==d['new'][rows,None]).mean(-1)])
    return dict(bound=bound,both_wrong=count(wrong),other=count(~wrong),
                out_both=count(wrong&outside),out_other=count(~wrong&outside),
                hit=hit,shadow=shadow)


def main():
    directory=Path('results')
    with (directory/'metrics.csv').open() as f:
        scores={(int(x['seed']),x['p'],x['policy'],x['world']):x for x in csv.DictReader(f)}
    with (directory/'decisions.csv').open() as f:
        verdicts=list(csv.DictReader(f))
    assert len(verdicts)==3 and len(scores)==480
    worst=0.
    for row in verdicts:
        seed=int(row['seed'])
        model=read(directory/f'fit_{seed}.npz')
        checks=[]
        for p in (3,4,5,7):
            d=read(directory/f'events_{seed}_{p}.npz')
            z=audit(d,model,p,seed)
            worst=max(worst,z['bound'])
            checks.append(z)
            for i,k in enumerate(['agent','restricted','random_outside','long','recent','next','cycle','random']):
                for j,w in enumerate(['stable','shift','miss_stable','miss_shift']):
                    assert float(scores[seed,str(p),k,w]['hit'])==z['hit'][i,j]/(512*6)
        for k in ('both_wrong','other','out_both','out_other'):
            assert int(row[k])==sum(c[k] for c in checks[:3])
        v=np.hstack([c['shadow'] for c in checks[:3]])
        assert v.shape[1]==int(row['selected'])
        np.testing.assert_allclose(v.mean(1),[float(row[k]) for k in ('real','permuted','forced')])
        print(seed,'observed and counterfactual checks passed')
    print('Observed decisions',3*4*512*4*8*16)
    print('Maximum score deficit compared with NumPy float64 forward pass',worst)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main()
