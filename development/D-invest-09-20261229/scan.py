"""Replay the archived D08 route using its own forward and delay code."""
from neural import *
DELAY=np.array([1,2,4,8,16,49])
def policy(x,w):
    a,b,u=fwd(x,w)
    p=np.exp(u-u.max(-1,keepdims=True))
    return a,b,p/p.sum(-1,keepdims=True)
def encode(at,times,signal):
    ok=times>0
    return np.concatenate([at[:,None]/48,signal/12.8,(at[:,None]-times)*ok/16,ok],1)
def inputs(t,k,times,signal,predictor):
    n=len(t)
    at=np.minimum(t[:,None]+np.array([1,4,8]),48)
    h=np.broadcast_to(times[:,None,:],(n,3,4))
    delta=np.broadcast_to(signal[:,None,:],(n,3,4))
    x=encode(at.reshape(-1),h.reshape(-1,4),delta.reshape(-1,4))
    forecast=sigmoid(fwd(x,predictor)[2]).reshape(n,3)
    return np.column_stack((forecast,1-t/48,np.full(n,1-k/12)))
def append(times,signal,t,d):
    return np.column_stack((t,times[:,:3])),np.column_stack((d,signal[:,:3]))
def schedule(w,pred,gap,u,legacy=False):
    t=np.zeros(N,int);times=np.zeros((N,4));signal=times.copy()
    actions=np.full((N,12),-1,dtype='i1')
    act=np.zeros((N,48),dtype=bool)
    probs=np.zeros((N,12,6))
    for k in range(12):
        ok=t<48
        if legacy:
            x=np.column_stack((signal[:,:3]/12.8,times[:,:3]>0,1-t/48,np.full(N,1-k/12)))
        else:x=inputs(np.minimum(t,48),k,times,signal,pred)
        p=policy(x,w)[-1]
        draw=(u[:,k,None]>=p.cumsum(1)).sum(1)
        actions[ok,k]=draw[ok];probs[ok,k]=p[ok]
        t=t+DELAY[draw]
        i=np.flatnonzero(t<=48)
        act[i,t[i]-1]=True
        data=np.zeros(N)
        data[i]=gap[i,t[i]-1]
        times,signal=append(times,signal,t*(t<=48),data)
    return act,actions,probs
def run():
    d=artifact('potential')
    dates=[];res=[]
    for s in (71,83,97):
        w=params(artifact('actor'+str(s)));pred=params(artifact('predict'+str(s)))
        u=artifact('uniform'+str(s))['u']
        out={}
        for on in [49,*range(9,33)]:
            high=(np.arange(1,49)>=on)&(np.arange(1,49)<on+6)
            good=d['shock']<np.where(high,.7,.03)
            gap=d['a']-np.where(good,d['b'][1],d['b'][0])
            route,action,_=schedule(w,pred,gap,u)
            out[f'mask{on}']=route
            out[f'signal{on}']=np.where(route,gap,0).astype('i1')
            out[f'delay_id{on}']=action
            if on==49:continue
            if on in (9,17,25):
                assert np.array_equal(route,artifact(f'exam{s}_t{on}_6')['route_own'][:,:,0])
            m=route[:,high]
            first=lambda t:np.where(t.any(1),t.argmax(1),6)
            assert np.array_equal(first(m),first(out['mask49'][:,high]))
            dates.append(dict(seed=s,onset=on,phase=(on-1)%8,miss=(~m.any(1)).mean(),
                              visits=m.sum(1).mean(),total=route.sum(1).mean()))
        save(f'scan{s}',**out)
        for k in range(8):
            l=[a for a in dates if a['seed']==s and a['phase']==k]
            res.append(dict(seed=s,phase=k,**{j:np.mean([a[j] for a in l]) for j in ('miss','visits','total')}))
        print(s,[round(a['miss'],4) for a in res[-8:]])
    write('onsets',dates);write('residues',res)
if __name__=='__main__':run()
