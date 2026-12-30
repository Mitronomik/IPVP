from market import *
def seal():
    for line in Path('LOCK.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
def payment(b):
    h=read(f'lock{b}')
    w=h['who'];d=h['budget'];length=d[...,None,:]
    idx,a0=tapes(b,read(f'bank{b}')['gaps'],w)
    a=np.stack([np.moveaxis(a0[i],1,-1)[d[i]//10-1,np.searchsorted(idx,w[i])[None]].swapaxes(-1,-2) for i in range(len(SEEDS))])
    c=PRICES[None,:2,None,None,:]
    v=np.stack([bscore(s,a[i],length[i],c[0]) for i,s in enumerate(SEEDS)])
    j=np.asarray([float(x[0]) for x in truth(b)])[w]
    pay=np.where(j[:,None,:,None,:]<0,j[:,None,:,None,:]*c,j[:,None,:,None,:])
    potential=(pay*(v>0)).mean(-1)-COST
    assert potential.shape==(5,2,48,16)
    save(f'out{b}',a=a,post=v,j=j,potential=potential)
    print(b,len(idx),flush=True)
if __name__=='__main__':
    seal()
    for b in BLOCK:payment(b)
