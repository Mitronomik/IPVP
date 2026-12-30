from lock import *
from confirm import check_lock
def decide(b):
    h=read(f'lock{b}');t=read(f'tape{b}')
    w=h['who'];d=h['budget'];length=d[...,None,:]
    a=np.stack([np.moveaxis(t['a'][i],1,-1)[d[i]//10-1,np.searchsorted(t['idx'],w[i])[None]].swapaxes(-1,-2) for i in range(len(SEEDS))])
    c=PRICES[None,:,None,None,:]
    v=np.stack([bscore(s,a[i],length[i],c[0]) for i,s in enumerate(SEEDS)])
    j=np.asarray([float(x[0]) for x in truth(b)])[w]
    pay=np.where(j[:,None,:,None,:]<0,j[:,None,:,None,:]*c,j[:,None,:,None,:])
    potential=(pay*(v>0)).mean(-1)-COST
    net=h['buy'][...,None]*potential[:,None]
    assert np.array_equal(net[:,4],potential)
    save(f'out{b}',a=a,post=v,j=j,potential=potential,net=net)
if __name__=='__main__':
    check_lock()
    for b in BLOCK:decide(b);print(b,flush=True)
