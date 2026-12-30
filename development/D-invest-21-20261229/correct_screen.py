"""One-time historical correction before any fresh evidence. No world draws or fitting."""
from design import *
def repair(b):
    z=read(f'bank{b}');p=read(f'plan{b}')
    a=z['obs']
    assert a.shape==(1152,2,80,4,2)
    truth=values(b)
    J=np.asarray([int(x[0]>0)-int(x[0]<0) for x in truth])
    bad={};good={};new={}
    for n in NOBS:
        prefix=f'b{n}_'
        x=a[:,:,:n]
        assert panel(x,z[f'ids{n}_1']).shape[3]==n
        layout=layouts(b,n,x,J)
        calc={}
        for k in SIZES:
            inp=panel(x,layout[f'ids{n}_{k}'])
            calc.update({f'b{n}_{k}_'+key:v for key,v in plans(inp).items()})
        if n==80:
            for d,e in [(layout,z),(calc,p)]:
                assert all(np.array_equal(v,e[key]) for key,v in d.items())
            print(b,'80 matches exactly',flush=True)
        else:
            assert all(np.array_equal(z[f'{field}10_1'].shape,z[f'{field}80_1'].shape) for field in ['ids','plus'])
            bad.update({k:z[k] for k in layout});bad.update({k:v for k,v in p.items() if k.startswith(prefix)})
            good.update(layout);new.update(calc)
    save('invalid10_'+str(b),**bad)
    z.update(good);p.update(new)
    for name,obj in [(f'bank{b}',z),(f'plan{b}',p)]:
        save('corrected'+name,**obj)
        Path(f'raw/corrected{name}.npz').replace(f'raw/{name}.npz')
if __name__=='__main__':
    for b in BLOCK:repair(b)
