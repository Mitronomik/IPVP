"""Fitted action values from logged chronological transitions only."""
from env import *
DIMS=(18,32,16,6)
def params(seed):
    r=rng(seed,4);w=[]
    for i,j in zip(DIMS,DIMS[1:]):
        z=np.sqrt(6/(i+j))
        w.extend([r.uniform(-z,z,(i,j)),np.zeros(j)])
    return w
def pack(w):return np.concatenate([a.ravel() for a in w])
def unpack(z):
    shapes=[i.shape for i in params(0)]
    return [v.reshape(i) for v,i in zip(np.split(z,np.cumsum([np.prod(i) for i in shapes])[:-1]),shapes)]
def forward(w,x):
    a=np.tanh(x@w[0]+w[1]);b=np.tanh(a@w[2]+w[3])
    return b@w[4]+w[5],a,b
def deriv(w,x,action,y):
    pred,a,b=forward(w,x)
    idx=np.arange(len(x)),action
    diff=pred[idx]-y;g=np.zeros_like(pred);g[idx]=diff/len(x)
    db=(g@w[4].T)*(1-b*b);da=(db@w[2].T)*(1-a*a)
    return .5*np.mean(diff**2),[x.T@da,da.sum(0),a.T@db,db.sum(0),b.T@g,g.sum(0)]
def dataset():
    data=[];offset=0
    for i in range(16):
        d=read('train%02d'%i);row=d['row'];time=d['time']
        ix=np.lexsort((time,row));r=row[ix];t=time[ix]
        v=profiles(d['s'][r],d['key'][ix],d['d'][ix],d['peak'][ix])
        x=np.column_stack(((t.astype(float)+1)/96,v/4))
        a=d['actions'][r,t];has=np.r_[r[1:]==r[:-1],False]
        assert (a>=0).all() and (a[has]==0).all() and (v[:,:5]<=0).all()
        nxt=np.where(has,offset+np.arange(len(r))+1,-1)
        cs=np.c_[np.zeros(len(d['s']),int),d['log'][:,:,1].cumsum(1)]
        pay=cs[r,np.where(has,np.roll(t,-1),96)]-cs[r,t]
        data.append((x,a,nxt,pay/256));offset+=len(r)
    return tuple(map(np.concatenate,zip(*data)))
def fit(seed,x,a,nxt,pay):
    w=params(seed);snap=[pack(w)];m=[0]*6;v=[0]*6
    r=rng(seed,5);trace=[];it=0
    for k in range(8):
        if k:
            val=np.concatenate([forward(w,x[j:j+8192])[0].max(1) for j in range(0,len(x),8192)])
            y=pay+np.where(nxt>=0,val[nxt],0.)
        else:y=pay
        for epoch in range(2):
            seq=r.permutation(len(y))
            for j in range(0,len(seq),512):
                idx=seq[j:j+512];it+=1
                loss,g=deriv(w,x[idx],a[idx],y[idx])
                for i,grad in enumerate(g):
                    m[i]=.9*m[i]+.1*grad;v[i]=.999*v[i]+.001*grad**2
                    w[i]-=.003*(m[i]/(1-.9**it))/(np.sqrt(v[i]/(1-.999**it))+1e-8)
                trace.append(loss)
            snap.append(pack(w))
    assert np.isfinite(snap).all() and np.isfinite(trace).all()
    return np.array(snap),np.array(trace).reshape(8,2,-1)
if __name__=='__main__':
    x,a,nxt,pay=dataset()
    print('offers',len(a),np.bincount(a),'continuations',sum(nxt>=0),flush=True)
    for name in ['Full','Clock']:
        if name=='Clock':x[:,1:]=0
        for seed in SEEDS:
            path,loss=fit(seed,x,a,nxt,pay)
            save(name+str(seed),path=path,loss=loss)
            print(name,seed,path.shape,loss.shape,loss.mean((1,2)),flush=True)
