"""Compare all arrays and all non-archive results. Supply four study directories and a new joint output."""
from pathlib import Path
import sys
import numpy as np


def compare(original, replay):
    rows = 0
    names = {p.name for p in original.iterdir()}
    if not names or names!={p.name for p in replay.iterdir()}:
        raise ValueError(f'Files differ in {original.name}')
    for name in sorted(names):
        a,b = original/name, replay/name
        if name.endswith('.npz'):
            with np.load(a,allow_pickle=False) as one,np.load(b,allow_pickle=False) as two:
                if sorted(one.files)!=sorted(two.files):
                    raise ValueError(name)
                for key in one.files:
                    np.testing.assert_array_equal(one[key],two[key],strict=True,err_msg=name+'/'+key)
                    rows += 1
        elif a.read_bytes()!=b.read_bytes():
            raise ValueError(f'Content differs in {name}')
    return rows


if __name__=='__main__':
    if len(sys.argv)!=6:
        raise SystemExit('python3 compare_replay.py ROUTING TEMPORAL DEPTH LIFE REPEAT')
    for prefix,name in zip(sys.argv[1:5],('D-routing-14','D-temporal-14','B-depth-14','Life-H14')):
        n = compare(Path(prefix)/'results',Path(sys.argv[5])/name/'results')
        print(name,n,'arrays verified, all tables and reports identical')
