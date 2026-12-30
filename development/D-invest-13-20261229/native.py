"""B. The decision path has no access to the outcome generator."""
from model import *
N=2048
def decide(k,s):
    w=None if s==0 else weights(s)
    def score(x):
        if w is None:
            present=x[:,:32:2].astype(bool)
            return ref(belief(np.where(present,4*x[:,1:32:2]+4,-1)),x[:,32]*64,.02,.1)
        return fwd(x,w)[2][:,0]
    history=np.full_like(k,-1)
    stop=np.full(N,17,'i1')
    start=np.full((N,17),np.nan)
    for n in range(17):
        ids=np.flatnonzero(stop==17)
        if not len(ids):break
        v=score(design(history[ids],0,.02,.1))
        assert np.isfinite(v).all()
        start[ids,n]=v
        stop[ids[v<=0]]=n
        if n<16:
            buy=ids[v>0]
            history[buy,n]=k[buy,n]
    eligible=(stop>=1)&(stop<=16)
    frozen=design(history,0,.02,.1)
    frozen.setflags(write=False)
    r=np.where(eligible,65,0).astype('i1')
    pause=np.full((N,64),np.nan)
    baseline=np.full(N,np.nan)
    baseline[eligible]=score(frozen[eligible])
    assert np.all(baseline[eligible]<=0)
    checked=0
    for d in range(1,65):
        ids=np.flatnonzero(r==65)
        if not len(ids):break
        x=design(history[ids],d,.02,.1)
        expected=frozen[ids].copy();expected[:,32]=d/64
        assert x.tobytes()==expected.tobytes()
        checked+=len(ids)
        v=score(x)
        assert np.isfinite(v).all()
        pause[ids,d-1]=v
        r[ids[v>0]]=d
    assert np.isfinite(pause).sum()==checked
    return dict(stop=stop,history=history,frozen=frozen,eligible=eligible,day=r,start=start,
                pause=pause,baseline=baseline,checked=checked)
def outcome(day,r0,flips,u):
    take=(day>0)&(day<65)
    a=np.flatnonzero(take);t=day[a]-1
    state=r0^flips[a,t]
    probe=np.full(N,-1,'i1')
    probe[a]=(u[a,t]<np.where(state,.7,.5)[:,None]).sum(1)
    realized=np.where(take,probe/4.-1-.1,0.)
    expected=np.zeros(N);expected[a]=.4*state-.1
    return dict(day=day,take=take,probe=probe,gain=realized,expected=expected)
def run():
    g=gen(0,2)
    u=g.random((N,16,8))
    trans=g.random((N,64))
    fresh=g.random((N,64,8))
    flips=np.cumsum(trans<.02,1)%2
    for i,v in enumerate(np.split(fresh,4)):save(f'fresh{i}',u=v)
    save('B',u=u,trans=trans)
    timer=first(ref(0,np.arange(65)[None,:],.02,.1))[0]
    profiles=[];reward=[];lengths=[]
    for r0 in (0,1):
        k=(u<(.5 if not r0 else .7)).sum(2).astype('i1')
        for s in (*SEEDS,0):
            a=decide(k,s)
            st=a['stop'];d=a['day'];en=a['eligible']
            paid=np.minimum(st,16)
            a['paid']=paid
            a['start_gain']=np.where(a['history']>=0,a['history']/4.-1-.1,0).sum(1)
            enough=(d>=3)&(d<=64)
            returned=en&(d<=64)
            keys=dict(seed=s,world=r0)
            profiles.append(dict(**keys,empty=(st==0).sum(),no_stop=(st==17).sum(),
                    stopped=en.sum(),short=((d==1)|(d==2)).sum(),never=(d==65).sum(),
                    long_return=enough.sum(),share=enough.mean(),conditional=enough[en].mean(),
                    median_day=np.median(d[returned]),mean_paid=paid.mean(),
                    mean_start_gain=a['start_gain'].mean(),checked=a['checked']))
            for n in range(18):
                ix=(st==n)
                lengths.append(dict(**keys,n=n,count=ix.sum(),long_return=enough[ix].sum(),
                    short=(returned[ix]&~enough[ix]).sum(),never=(d[ix]==65).sum()))
            for kind,day in [('own',d),('timer',np.where(en,timer,0)),('frozen',np.where(en,65,0))]:
                # Identical information before buying. Neither outcome enters decide().
                real=outcome(day,r0,flips,fresh)
                twin=outcome(day.copy(),r0,np.zeros_like(flips),fresh)
                assert np.array_equal(real['day'],twin['day'])
                for label,result in [('switch',real),('constant',twin)]:
                    a.update({kind+'_'+label+'_'+key:z for key,z in result.items()})
                    t=result['take']
                    reward.append(dict(**keys,rule=kind,continuation=label,returns=t.sum(),
                            observed_q=result['probe'][t].mean()/8 if t.any() else np.nan,
                            gain_per_return=result['gain'][t].mean() if t.any() else np.nan,
                            gain_per_start=result['gain'].mean(),expected_per_start=result['expected'].mean()))
            save(f'B{s}_{r0}',**a)
    write('native',profiles);write('rewards',reward);write('lengths',lengths)
if __name__=='__main__':run()
