from core import *
import sys
def prepare(d):
    for line in Path('D43.sha256').read_text().splitlines():
        sha,p=line.split('  ')
        assert hashlib.sha256((d/p).read_bytes()).hexdigest()==sha,p
    assert Path('core.py').read_bytes()==(d/'core.py').read_bytes()
    assert Path('raw/readers.npz').read_bytes()==(d/'raw/readers.npz').read_bytes()
    table=read('readers')
    vectors={}
    for s in SEEDS:
        idx=table['id%d'%s];assert idx.shape==(2,48,3,3,2)
        _,_,x,y,k=np.indices(idx.shape)
        np.testing.assert_array_equal(idx,np.where(k,y,x))
        np.testing.assert_array_equal(idx,table['logits%d'%s][...,:3].argmax(-1))
        for a in ARMS:
            with np.load(d/f'raw/Prior50fit{a}{s}.npz') as prev:
                v=prev['path'][-1]
                assert v.shape==(651,) and v.dtype==np.float64 and np.isfinite(v).all()
                vectors[a+str(s)]=v
    save('weights',**vectors)
    with np.load(d/'raw/tree.npz') as prev:
        save('original',reward=prev['reward'],**{str(s):prev['Prior50'+str(s)] for s in SEEDS})
    print('D43 hashes, 8640 lookups, 10 final GRU controllers, 5 original Rel trees verified and retained')
if __name__=='__main__':prepare(Path(sys.argv[1]))
