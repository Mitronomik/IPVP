from policy import *
from outcome import seal,BLOCK
METHODS=['Native','Init','Closed','Greedy','Random','Border','NoMask','ShortClock','Shuffle','YokeRandom','YokeBorder']
def choose(priority,pool,amount):
    rank=top(np.where(pool,priority,-np.inf),priority.shape[1])
    pos=np.argsort(rank,axis=1)
    assert np.all(amount<=pool.sum(1))
    return pos<amount[:,None]
def play(a,w,T,name,coins,observe,yoke=None):
    n=len(a)
    mem=state(a)
    history=[];details=[];return_counts=[]
    for t in range(T):
        left=T-t-1
        z,_=predict27(inputs27(a,mem,0 if name=='ShortClock' else left,name=='NoMask'),w)
        known=mem[0]>0
        if t==0 or name=='Closed':
            z=a.copy()
        if t and name in ('Greedy','Random','Border'):
            z=np.divide(mem[1],mem[0],out=a.copy(),where=known)
        chosen=mask(a,top(z))
        if t and left:
            key=coins[:,t] if name.endswith('Random') else -abs(a)
            if name in ('Random','Border'):
                pool=~known & ~chosen
                k=np.minimum(pool.sum(1),2)
                chosen=choose(key,pool,k)|choose(z,chosen,8-k)
            if name.startswith('Yoke'):
                k=yoke[:,t]
                chosen=choose(key,~known,k)|choose(z,known,8-k)
        assert np.all(chosen.sum(1)==8)
        return_counts.append((chosen&~known).sum(1))
        if t==1 and name in ('Native','Init'):
            fake=(np.ones_like(a),mem[2],mem[2])
            fakez=predict27(inputs27(a,fake,left),w)[0]
            details=[fakez,mask(a,top(fakez))]
        earned=observe(t,chosen).reshape(n,8)
        paid=np.full_like(a,np.nan);paid[chosen]=earned.ravel()
        update(mem,chosen,(np.roll(earned,1,axis=1) if name=='Shuffle' else earned).ravel())
        history.append((chosen,paid,z))
    pick,pay,score=map(lambda x:np.stack(x,axis=1),zip(*history))
    out=dict(pick=pick,reward=pay,rank=score,new=np.stack(return_counts,1))
    if details:out.update(fakez=details[0],fake=details[1])
    return out
def bundle(b,i):
    h=read(f'lock{b}')
    a=h['prior'][i].reshape(2,24,2).transpose(0,2,1)
    a=np.repeat(a[:,:,None,:],3,axis=2).reshape(12,24)
    coin=h['coin'][i].reshape(12,4,24)
    y=read(f'out{b}')['potential'][i].reshape(2,24,2,16).transpose(0,2,3,1)
    return a,coin,y[:,:,:12].reshape(12,4,24),np.repeat(y[:,:,12:].mean(2)[:,:,None,:],3,2).reshape(12,24)
def weights27(s,name):
    return start(s) if name=='Init' else unpack(read(('NoMask' if name=='NoMask' else 'Native')+str(s))['path'][-1])
def run(b):
    output={}
    for i,s in enumerate(SEEDS):
        a,coin,y,reference=bundle(b,i)
        for T in (2,4):
            for name in METHODS:
                u=play(a,weights27(s,name),T,name,coin,lambda t,m:y[:,t][m],output.get(f'{s}_{T}_Native_new'))
                output.update({f'{s}_{T}_{name}_{k}':v for k,v in u.items()})
    save(f'play{b}',**output)
    print(b,len(output),flush=True)
if __name__=='__main__':
    seal()
    for b in BLOCK:run(b)
