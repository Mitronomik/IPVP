"""Strict replication check. Timestamps inside ZIP containers are ignored."""
from pathlib import Path
import sys
import numpy as np


def compare(first,second):
    files = sorted(x.name for x in first.iterdir())
    if not files or files!=sorted(x.name for x in second.iterdir()):
        raise ValueError('Inventory mismatch')
    total = 0
    for name in files:
        if name.endswith('.npz'):
            with np.load(first/name,allow_pickle=False) as a,np.load(second/name,allow_pickle=False) as b:
                if set(a)!=set(b):
                    raise ValueError(name)
                for k in a:
                    np.testing.assert_array_equal(a[k],b[k],strict=True,err_msg=name+'/'+k)
                    total += 1
        elif (first/name).read_bytes()!=(second/name).read_bytes():
            raise ValueError(name)
    return total


if __name__=='__main__':
    print(compare(Path(sys.argv[1]),Path(sys.argv[2])),'arrays verified. Matching JSON and inventory.')
