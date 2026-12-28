"""Audit per-level tests, nesting and model-selection criteria from archived arrays."""
from check import np,root,sha,read,eq,close,table,verify_arrays,flags

def audit(row):
    seed=int(row['seed'])
    p=root/'artifacts'/f'choice_{seed}.zip'
    _,d=read(p)
    m,a=read(root/'artifacts'/f'scale_{seed}.zip')
    assert m['sha256']==sha(p)
    assert m['levels']==[1,4,16,32]
    eq(a['common_expected'][:,:,:2],a['uniform_expected'][:,:,:2])
    for name in ['X','weakL','weakP']:
        assert a[name+'_bits'].shape==(8,196608//8)
        for k in m['levels']:
            assert a[name+str(k)+'_fixed'].shape==(8,1536*k//8)
    for tag in ('common','uniform'):
        for j,k in enumerate(m['levels']):
            key=tag+'_'
            arrays={label[len(key):]:v[:,j::4].swapaxes(0,1).reshape(24,*v.shape[2:])
                    for label,v in a.items() if label.startswith(key)}
            eq(arrays['boost'],.8)
            close(np.trace(arrays['stat'][:,:7],axis1=1,axis2=2),k*6144)
            eq(arrays['expected'][:8],.5)
            assert np.all(abs(arrays['expected']-.5)<=.048001)
            b,v=verify_arrays(d,seed,arrays,np.tile(np.arange(8),3))
            prefix=tag+str(k)+'_'
            successful=(v[:,0]-.5>.02)&(b[:,0]>=2)
            for i,label in enumerate(m['modes']):
                ix=slice(i*8,(i+1)*8)
                close(float(row[prefix+label+'_success']),successful[ix].mean())
                close(float(row[prefix+label+'_accepted']),(b[ix,0]!=0).mean())
                close(float(row[prefix+label+'_selected']),v[ix,0].mean())
            eq(int(row[prefix+'pass']),int(all(flags(b,v))))
    print(seed,192,'OK')
if __name__=='__main__':
    rows=table('scale_systems.csv')
    assert len(rows)==len(set(r['seed'] for r in rows))==24
    for r in rows: audit(r)
