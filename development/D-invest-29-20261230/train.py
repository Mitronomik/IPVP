"""Own-payoff learning, no counterfactual labels. Packed log and deterministic replay."""
from world import *
import sys
ARMS=['Native','NoAge','StaticTrain']
def train(s,arm,replay):
    r=rng(s,11);e=rng(s,12);w=init(s);m=[x*0 for x in w];v=[x*0 for x in w]
    tag=arm+str(s);blind=arm=='NoAge'
    n=128;t=0;trace=[];snap=[pack(w)];record=[]
    if replay:stored=read(tag)
    for ep in range(64):
        if not replay:
            d=sample(r,n,64)
            potential,evidence=outcomes(d,reset_path(d,0 if arm=='StaticTrain' else .06))
        mem=np.zeros((n,8),'i1');age=np.zeros(n,'i1')
        for j in range(64):
            i=64*ep+j
            x=xview(mem,age,blind)
            pred=forward(w,x)[0][:,0]
            explore=e.random(n)<.50-.40*i/4095
            buy=np.where(explore,e.integers(2,size=n,dtype='i1')==1,pred>0)
            if replay:
                u=stored['log'][ep,j]
                assert np.array_equal(buy,u[:,0]) and np.array_equal(explore,u[:,1])
                y2=u[:,2];sig=u[:,3:5]
            else:
                y2=np.where(buy,potential[:,j],0)
                sig=np.where(buy[:,None],evidence[:,j],0)
                record.append(np.column_stack((buy,explore,y2,sig)).astype('i1'))
            assert not sig[~buy].any() and not y2[~buy].any()
            loss=0.
            if buy.any():
                t+=1
                loss=step(w,m,v,t,x[buy],y2[buy])
            trace.append([t,buy.sum(),explore.sum(),int(y2.sum()),loss])
            update(mem,age,sig)
        snap.append(pack(w))
        if replay:assert snap[-1].tobytes()==stored['path'][ep+1].tobytes()
    assert np.isfinite(snap).all() and np.isfinite(trace).all()
    if replay:assert np.array(trace).tobytes()==stored['trace'].tobytes()
    else:save(tag,log=np.array(record).reshape(64,64,n,5),path=np.stack(snap),trace=np.array(trace))
    print(tag,t,'steps',int(np.array(trace)[:,1].sum()),'paid','identical' if replay else 'fit',flush=True)
if __name__=='__main__':
    again='replay' in sys.argv
    if not again:calibration()
    for s in SEEDS:
        for arm in ARMS:train(s,arm,again)
