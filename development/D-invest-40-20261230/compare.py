"""Verify D39 controls rather than relying on nominally matched seeds."""
from model import *
import sys
root=Path(sys.argv[1])
for line in Path('D39.sha256').read_text().splitlines():
    sha,p=line.split('  ')
    assert hashlib.sha256((root/p).read_bytes()).hexdigest()==sha
for s in SEEDS:
    for a in ('Read','Free','Key'):
        file=f'raw/fit{a}{s}.npz'
        with np.load(root/file) as old,np.load(file) as now:
            assert old.files==now.files
            for field in old.files:
                x,y=old[field],now[field]
                assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
            if a!='Key':
                cut=read(f'fit{a}Cut{s}')
                assert now['path'][0].tobytes()==cut['path'][0].tobytes()
                assert now['selected'][0].tobytes()==cut['selected'][0].tobytes()
                assert np.array_equal(now['stats'][0,:4],cut['stats'][0,:4])
            print(a,s,'all historical arrays identical')
