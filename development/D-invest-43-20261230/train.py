"""Reproduce the original and change only the prior of the training regimes."""
import core
from core import *
import sys
def verify(d):
    for line in Path('D42.sha256').read_text().splitlines():
        sha,p=line.split('  ')
        assert hashlib.sha256((d/p).read_bytes()).hexdigest()==sha,p
    assert Path('core.py').read_bytes()==(d/'core.py').read_bytes()
    assert Path('raw/readers.npz').read_bytes()==(d/'raw/readers.npz').read_bytes()
    lookups=read('readers')
    for s in SEEDS:
        idx=lookups['id%d'%s];assert idx.shape==(2,48,3,3,2)
        _,_,x,y,k=np.indices(idx.shape)
        np.testing.assert_array_equal(idx,np.where(k,y,x))
        np.testing.assert_array_equal(idx,lookups['logits%d'%s][...,:3].argmax(-1))
    print('D42 verified, including 8640 lookups')
def regimes(j,prior):
    high=tape(3,j,128)['regime']<prior
    random=np.random.default_rng([2026123042,1,j])
    seq=[high]
    for _ in range(3):seq.append(random.permutation(seq[-1]))
    a=np.repeat(seq,3,axis=0)
    assert (a.sum(1)==high.sum()).all()
    return a
MODES={'Prior75':.75,'Prior50':.5}
def make(d):
    data={}
    for mode,prior in MODES.items():
        m=np.stack([regimes(j,prior) for j in range(1,481)])
        data[mode]=m
        print(mode,'H rate',m.mean(),'changes per episode counts',np.bincount((m[:,1:]!=m[:,:-1]).sum(1).ravel()))
        print('Transitions',np.sum((m[:,1:]!=m[:,:-1]),axis=(0,2)))
    with np.load(d/'raw/regimes.npz') as prev:np.testing.assert_array_equal(prev['high'],data['Prior75'])
    assert (data['Prior50']<=data['Prior75']).all()
    save('regimes',**data)
    core.test()
def train(d,s):
    data=read('regimes')
    for a in ARMS:
        for mode,prior in MODES.items():
            m=data[mode]
            def env(z,constant):
                # The inherited static value is never used to set a trajectory.
                if not np.array_equal(z['regime']<prior,m[env.j,0]):raise ValueError('initial mode')
                rate=np.where(m[env.j],.9,.1)
                env.j+=1
                return environment(z,rate)
            env.j=0
            print(mode,s,a,flush=True)
            core.environment=env
            core.save=lambda name,**data:save(mode+name,**data)
            try:core.fit(a,s)
            finally:core.environment=environment
            assert env.j==480
            f=read(f'{mode}fit{a}{s}')
            with np.load(d/f'raw/Changefit{a}{s}.npz') as prev:
                if mode=='Prior75':
                    for k in f:
                        print('D42',k,'exact',np.array_equal(f[k],prev[k]),'max diff',abs(f[k]-prev[k]).max())
                else:assert np.array_equal(f['path'][0],prev['path'][0])
if __name__=='__main__':
    d=Path(sys.argv[1]);verify(d)
    if len(sys.argv)==2:make(d)
    else:train(d,int(sys.argv[2]))
