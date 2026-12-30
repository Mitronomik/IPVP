"""Check the exact numerical replay and decoded CSV content."""
import gzip
from pathlib import Path
import sys
import numpy as np


def compare(original,replay):
    assert (original/'results/summary.json').read_bytes()==(replay/'results/summary.json').read_bytes()
    print('summary.json matched exactly')
    for panel in ('test','confirm'):
        name = 'results/'+panel+'.npz'
        with np.load(original/name,allow_pickle=False) as a, np.load(replay/name,allow_pickle=False) as b:
            assert sorted(a.files)==sorted(b.files)
            for k in a.files:
                np.testing.assert_array_equal(a[k],b[k],strict=True)
            print(name,len(a.files),'arrays matched exactly')
    for file in ('segments.csv.gz','sources.csv.gz','lines.csv','feedback.csv.gz','tests.csv'):
        left,right = [(folder/'tables'/file).read_bytes() for folder in (original,replay)]
        if file.endswith('.gz'):
            left,right = gzip.decompress(left),gzip.decompress(right)
        assert left==right
        print(file,len(left.splitlines())-1,'records matched exactly')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B compare23.py ORIGINAL_DIR REPLAY_DIR')
    compare(*map(Path,sys.argv[1:]))
