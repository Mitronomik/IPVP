"""Frozen B43 on a direct-coded source from B42. The agent sees only accuracy counts."""
from run43 import ROOT,read,save,same,restore,trial,COHORT,NAMES,hashlib,sys,np
BLOCKS=[4,8,36,144,24,64]
LABELS=['4','12','48','192','copies']
N=4096
PRICE=.008

def collect(seed,params):
    rng=np.random.default_rng([seed,434])
    good=rng.permutation(np.arange(N)%2==0)
    chunks=[]
    for size in BLOCKS:
        truth=rng.random((N,size))<.60
        signal=rng.random((N,size))<np.where(good[:,None],np.where(truth,.86,.14),.572)
        chunks.append(np.stack([((2*truth+signal)==j).sum(1) for j in range(4)],1))
    blocks=np.stack(chunks).astype('uint8')
    correct=blocks[:,:,0]+blocks[:,:,3]
    counts=correct[:4].cumsum(0,dtype='int32')
    data=dict(good=good,blocks=blocks)
    for i,name in enumerate(NAMES):
        pair=restore(params,name)
        decisions=[]
        for j,size in enumerate([4,12,48,192,192]):
            k=counts[j] if j<4 else counts[0]*48
            decisions.append(trial(pair,bool(i),k,np.full(N,size),np.full(N,.64),
                                  np.full(N,PRICE),lambda mask:correct[4,mask]))
        data[name]=np.stack(decisions)
    return data

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('collect','replay')
    for row in COHORT:
        seed=int(row['seed'])
        parent=ROOT/f'artifacts/experience_{seed}.zip'
        _,weights=read(parent)
        meta=dict(row=row,order=LABELS,chunks=BLOCKS,price=PRICE,
                  parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
        d=collect(seed,weights)
        path=ROOT/f'artifacts/source_{seed}.zip'
        if mode=='collect':
            save(path,meta,d)
        h,data=read(path)
        assert meta==h
        same(d,data)
        print(f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}',flush=True)
