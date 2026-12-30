"""Bit-exact comparison of the JSON, numerical arrays and uncompressed tables."""
from pathlib import Path
import gzip
import sys
import numpy as np


def compare(original,replay):
    assert (original/'results/summary.json').read_bytes()==(replay/'results/summary.json').read_bytes()
    print('summary.json matched')
    with np.load(original/'results/paired.npz',allow_pickle=False) as a,np.load(replay/'results/paired.npz',allow_pickle=False) as b:
        assert sorted(a.files)==sorted(b.files)
        for k in a.files:
            np.testing.assert_array_equal(a[k],b[k],strict=True)
        print(len(a.files),'arrays matched')
    tables = sorted(path.name for path in (original/'tables').iterdir())
    assert tables==['choices.csv','confirm.csv.gz','contrasts.csv','pairs.csv','test.csv.gz','tests.csv','worlds.csv']
    for name in tables:
        old,new = [(folder/'tables'/name).read_bytes() for folder in (original,replay)]
        if name.endswith('.gz'):
            old,new = gzip.decompress(old),gzip.decompress(new)
        assert old==new
        print(name,len(old.splitlines())-1,'records matched')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B compare26.py ORIGINAL_DIR REPLAY_DIR')
    compare(*map(Path,sys.argv[1:]))
