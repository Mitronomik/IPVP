"""Recompute the policies, forecasts and criteria from weights in float64. No simulator imports."""
import csv,zipfile,io
import numpy as np

def load(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False).astype(float)
def cell(m,h,u):
    x=np.eye(8)[u%8]*np.where(u>7,1.,-1.)[:,None]
    z,g=np.split(1/(1+np.exp(-np.concatenate((x,h),axis=1)@m['W']-m['b'])),2,axis=1)
    t=np.tanh(np.concatenate((x,g*h),1)@m['U']+m['u'])
    return z*h+(1-z)*t
def prob(m,h):return 1/(1+np.exp(-(h@m['P']+m['p'])))
def gain(r,p,q):
    f=np.stack([np.take_along_axis(p,q,1),np.take_along_axis(p,q^1,1)],2)
    return (np.tanh((2*f-1)@r['A']+r['a'])@r['B']+r['b'])[:,:,0]
def weights(z):
    return ({k:load(z,'memory/1600/'+k) for k in 'WbUuPp'},
            {k:load(z,'router/1000/'+k) for k in 'AaBb'})
def verify(i,row):
    seed=8100000+i*101
    with zipfile.ZipFile(f'artifacts/train_{seed}.zip') as z:m,r=weights(z)
    with zipfile.ZipFile(f'artifacts/test_{seed}.zip') as z:
        def a(k):return load(z,k).astype(int)
        q=a('world/available');law=a('world/law')
        n=len(law);ii=np.arange(n);alarm=a('world/alarm')
        OLD=1-((q^1)%2)
        y=((q^1)%2+(law[:,None]//np.array([1,2,4,8]))%2)%2
        diff=y!=OLD;cue=np.arange(4)==alarm[:,None]
        h=np.zeros((n,24))
        for t in a('world/past'):h=cell(m,h,t)
        worst=0.;tie=0.;gap=0.;obs={}
        for arm in ['change','stable','fault','blind','random','balanced','uncertain','replay_old']:
            u=a(arm+'/observed');acts=a(arm+'/actions');rank=a('world/rank')
            cnt=np.zeros((n,4),int)
            prev=h.copy();allstates=[prev.copy()]
            for j,new in enumerate(u):
                if j==0:ix=alarm
                else:
                    ix=acts[j-1]-1
                    if arm=='replay_old':assert np.array_equal(ix,a('change/actions')[j-1]-1)
                    else:
                        p=prob(m,prev);values=gain(r,p,q)
                        if arm in ['random','balanced','uncertain']:
                            values=np.ones_like(values)
                            if arm=='balanced':values=13-cnt
                            if arm=='uncertain':
                                w=np.take_along_axis(p,q,1);values=w*(1-w)
                            values[j-1>=a('change/counts').sum(1)]=-1.
                        # Sort candidates by the recorded tie priority, with wait first.
                        order=np.argsort(rank[j-1],axis=1)
                        seq=np.column_stack([np.zeros(n),np.take_along_axis(values,order,1)])
                        sp=np.column_stack([np.full(n,-1),order])[ii,seq.argmax(1)]
                        ex=np.column_stack([np.zeros(n),values])
                        err=(ex[ii,sp+1]-ex[ii,ix+1]).max()
                        gap=max(gap,err);tie+=int((sp!=ix).sum())
                        assert err<1.e-5,(i,arm,j,err)
                k=ii[ix>=0];kind=ix[k]
                assert np.all(new[ix<0]==255)
                assert np.all(new[k]%8==q[k,kind])
                v=OLD if (arm in ('fault','replay_old') and j>0) or (arm=='stable') or (arm=='blind' and j==0) else y
                assert np.all(new[k]//8==1-v[k,kind])
                if j:cnt[k,kind]+=1
                prev[k]=cell(m,prev[k],new[k])
                allstates.append(prev.copy())
            allstates=np.stack(allstates)
            preds=prob(m,allstates)
            obs[arm]=np.take_along_axis(preds,(q^1)[None],axis=2)
            assert np.array_equal(cnt,a(arm+'/counts'))
            for tag,v in [('states',allstates),('pred',preds)]:
                ref=load(z,arm+'/'+tag)
                if len(ref)==2:v=v[[0,-1]]
                worst=max(worst,abs(ref-v).max())
        assert worst<1.e-5
        predicted=(obs['change'][-1]>.5)
        ok=predicted==y
        def avg(x,g):return np.mean([q[b].mean() for q,b in zip(x,g) if b.any()])
        d=avg(np.where(OLD,obs['stable'][1]-obs['change'][1],obs['change'][1]-obs['stable'][1]),cue)
        probe=lambda tag:np.mean((a(tag+'/actions')[0]==alarm+1))
        D=((obs['change'][0]>.5)==OLD).mean()>=.9 and d>=.10 and probe('change')>=.6 and probe('change')-probe('stable')>=.25
        R=avg(ok,diff)>=.85 and avg(ok,diff)-avg((obs['change'][0]>.5)==y,diff)>=.5 and avg((obs['fault'][-1]>.5)==OLD,cue)>=.9 and ((obs['stable'][-1]>.5)==OLD).mean()>=.9
        T=avg(ok,diff&~cue)>=.85 and avg(ok,~diff)>=.90 and min(ok[law==num].mean() for num in np.unique(law))>=.80
        assert [int(b) for b in (D,R,T,D and R and T)]==[int(row[k]) for k in ['D','R','T','joint']]
        assert abs(float(row['drop'])-d)<1e-5
        assert abs(float(row['other_changed'])-avg(ok,diff&~cue))<1e-10
        print(i,'max_error',worst,'different_choices',tie,'max_score_gap',gap,'D R T',int(D),int(R),int(T))
if __name__=='__main__':
    with open('results/criteria.csv') as f:
        for index,row in enumerate(csv.DictReader(f)):verify(index,row)
