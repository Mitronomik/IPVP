"""Reproduce the original and change only the temporal assignment of training regimes."""
import core
from core import *
import sys
def verify(d):
    for line in Path('D41.sha256').read_text().splitlines():
        sha,p=line.split('  ')
        assert hashlib.sha256((d/p).read_bytes()).hexdigest()==sha,p
    assert Path('core.py').read_bytes()==(d/'model.py').read_bytes()
    assert Path('raw/readers.npz').read_bytes()==(d/'raw/readers.npz').read_bytes()
    lookups=read('readers')
    for s in SEEDS:
        idx=lookups['id%d'%s];assert idx.shape==(2,48,3,3,2)
        _,_,x,y,k=np.indices(idx.shape)
        np.testing.assert_array_equal(idx,np.where(k,y,x))
        np.testing.assert_array_equal(idx,lookups['logits%d'%s][...,:3].argmax(-1))
    print('D41 verified, including 8640 lookups')
def regimes(j):
    high=tape(3,j,128)['regime']<.75
    random=np.random.default_rng([2026123042,1,j])
    seq=[high]
    for _ in range(3):seq.append(random.permutation(seq[-1]))
    a=np.repeat(seq,3,axis=0)
    assert (a.sum(1)==high.sum()).all()
    return a
def make():
    m=np.stack([regimes(j) for j in range(1,481)])
    save('regimes',high=m)
    print('H rate',m.mean(),'changes per episode counts',np.bincount((m[:,1:]!=m[:,:-1]).sum(1).ravel()))
    print('Transitions',np.sum((m[:,1:]!=m[:,:-1]),axis=(0,2)))
    core.test()
def train(d,s):
    m=read('regimes')['high']
    # Preserve the core training routine byte-for-byte, apart from injected
    # environment argument at the single call and output filename.
    oldroll=core.rollout
    def changed(w,arm,reader,j,r):
        def env(z,constant):
            assert np.array_equal(constant,np.where(m[j-1,0],.9,.1))
            return environment(z,np.where(m[j-1],.9,.1))
        core.environment=env
        try:return oldroll(w,arm,reader,j,r)
        finally:core.environment=environment
    for a in ARMS:
        for mode in ('Static','Change'):
            print(mode,s,a,flush=True)
            core.rollout=oldroll if mode=='Static' else changed
            core.save=lambda name,**data: save(mode+name,**data)
            core.fit(a,s)
            f=read(f'{mode}fit{a}{s}')
            with np.load(d/f'raw/fit{a}{s}.npz') as prev:
                if mode=='Static':
                    for k in f:
                        print('D41',k,'exact',np.array_equal(f[k],prev[k]),'max diff',abs(f[k]-prev[k]).max())
                else:assert np.array_equal(f['path'][0],prev['path'][0])
if __name__=='__main__':
    d=Path(sys.argv[1]);verify(d)
    if len(sys.argv)==2:make()
    else:train(d,int(sys.argv[2]))
