"""Acceptance from archived exposures, then purchase regressions on disjoint panels."""
from allocate import *
def prior(tag,*keys):
    with np.load(prior_dir(24)/(tag+'.npz')) as u:
        return [u[k] for k in keys]
def fresh(b,i,w):
    idx,a=prior('tape'+str(b),'idx','a')
    k=np.searchsorted(idx,w)
    assert np.array_equal(idx[k],w)
    return np.take(a[i],k,axis=-1) # size,repeat,row,slot
def final_x(a,length,c):
    return np.stack(np.broadcast_arrays(a,length,c==4),-1)
def pre_x(x,l,length,c):
    return np.concatenate([np.broadcast_to(x,(*l.shape,8)),final_x(l,length,c)],-1)
def run(i,s):
    w,j,blocks=prior(f'valueData{s}','who','j','blocks')
    scores=np.concatenate([fresh(b,i,w[blocks==b]) for b in np.unique(blocks)],axis=2)
    assert scores.shape==(3,8,len(w),2)
    lengths=np.arange(1,4)[:,None,None,None]
    c=np.array([1,4])[:,None,None,None,None]
    bx=final_x(scores,lengths,c)
    by=np.broadcast_to(np.where(j<0,c*j,j),bx.shape[:-1])
    model=fit(bx.reshape(-1,3),by.ravel(),s,70,(16,8),8)
    save('B'+str(s),**model)
    print(s,'B',by.size,model['steps'],model['loss'][-1],flush=True)
    save(f'postTrain{s}',a=scores,j=j,who=w,blocks=blocks)
    train_entry(i,s,model,lengths,c)
def train_entry(i,s,model,lengths,c):
    ex=[];ey=[];bind=[];result=[]
    for b in range(901,913):
        who,raw=prior(f'lock{b}','who','x');w=who[i];x=raw[i]
        j=prior(f'out{b}','j')[0][i]
        a=fresh(b,i,w)
        take=score(model,final_x(a,lengths,c))>0
        pay=np.where(j<0,c[:,0]*j,j)
        old=(a>0).mean(axis=1)*pay
        new=take.mean(axis=2)*pay
        C=np.broadcast_to(c[:,0],old.shape)
        raw=np.broadcast_to(x,(*C.shape,8))
        X=pre_x(raw,predict(s,raw,C),lengths[:,0],C)
        ex.append(X);ey.append(np.stack([old,new]))
        result.append(take)
        bind.append(np.column_stack([np.full(len(w),b),w]))
    X=np.concatenate(ex,axis=2)
    Y=np.concatenate(ey,axis=3)
    save(f'preTrain{s}',x=X,y=Y,takeB=np.concatenate(result,axis=3),bind=np.vstack(bind))
    for k,target in enumerate('AB'):
        z=reg(X,Y[k],s,71+k)
        save('E'+target+str(s),**z)
        print(s,'E'+target,Y[k].size,z['steps'],z['loss'][-1],flush=True)
if __name__=='__main__':
    for i,s in enumerate(SEEDS):run(i,s)
