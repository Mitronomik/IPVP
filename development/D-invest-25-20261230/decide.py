"""One policy decision per purchased prefix, plus isolated counterfactuals."""
from learn import *
from confirm import check_lock
METHODS=['ForceA','GateA','ForceB','GateB','BlindB','HighB','FlipB','Zero']
def decide(b):
    h=read(f'lock{b}');t=read(f'tape{b}')
    w=h['who'];d=h['budget'];length=d[...,None,:]/10
    a=np.stack([np.moveaxis(t['a'][i],1,-1)[d[i]//10-1,np.searchsorted(t['idx'],w[i])[None]].swapaxes(-1,-2) for i in range(len(SEEDS))])
    c=PRICES[None,:,None,None,:]
    bb=np.stack([score(read(f'B{s}'),final_x(a[i],length[i],np.array([1,4])[:,None,None,None,None])) for i,s in enumerate(SEEDS)])
    low=bb[:,0]>0;high=bb[:,1]>0
    learned=np.where(c==4,high,low)
    flip=np.where(c==4,low,high)
    old=a>0
    potential=np.stack([old,old,learned,learned,low,high,flip,np.zeros_like(low)],1)
    buy=np.ones(potential.shape[:4],bool)
    buy[:,1]=h['entry'][:,0];buy[:,3]=h['entry'][:,1];buy[:,-1]=False
    take=potential&buy[...,None,None]
    j=np.asarray([float(x[0]) for x in truth(b)])[w]
    cost=np.maximum(-j[:,None],0)*PRICES[None,:,None,:]
    lost=cost[:,None,:,:,None,:]*take
    earned=np.maximum(j[:,None,None,:,None,:],0)*take
    net=(earned-lost).mean(-1)-COST*buy[...,None]
    assert np.isfinite(net).all()
    save(f'out{b}',a=a,bb=bb,j=j,methods=METHODS,buy=buy,take=take,lost=lost,earned=earned,net=net)
if __name__=='__main__':
    check_lock()
    for b in BLOCK:decide(b);print(b,flush=True)
