"""Audit the matched recommendation tapes and the information available at each decision."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np


def tape(d,panel):
    base,lo,hi = (231101,4,11) if panel=='test' else (231201,2,7)
    n = len(d['seeds'])
    rng = np.random.default_rng(base+80000)
    causes = np.zeros((n,48),int)
    for row in causes:
        kind = rng.integers(3)
        at = 0
        while at<48:
            stop = at+rng.integers(lo,hi+1)
            row[at:stop] = kind
            kind = (kind+rng.integers(1,3))%3
            at = stop
    np.testing.assert_array_equal(causes,d['cause'][:,0])
    a,b = rng.integers(11,16,n),rng.integers(29,35,n)
    np.testing.assert_array_equal(np.column_stack((a,b)),d['bounds'])
    coins = rng.random((n,48))
    flip = rng.integers(1,3,(n,48))
    t = np.arange(48)
    first = t<a[:,None]
    for w,high in ((0,first|(t>=b[:,None])),(6,True),(7,first)):
        correct = coins<np.where(high,.9,.1)
        expected = np.roll(d['witness'],1,axis=1)
        expected[~correct] = (expected[~correct]+flip[~correct])%3
        expected[:,0] = -1
        np.testing.assert_array_equal(expected,d['cue'][:,w])
        read = np.where(expected==0,d['loc'][:,w]+1,expected+6)
        read[:,0] = -1
        np.testing.assert_array_equal(read,d['proposal'][:,w,:,1])


def input_timing(d,z):
    # H23 uses a clipped error and two indicators, not an unrestricted current diagnosis.
    def channels(w):
        active = d['action'][:,w]
        q = d['route'][:,w]
        obs = np.take_along_axis(d['diag'][:,w],np.maximum(0,q.astype(int)-2),axis=-1)
        known = (q>=2)&(obs>=0)
        mismatch = known&(d['cue'][:,w,:,None]!=obs)&(d['cue'][:,w,:,None]>=0)
        loss = np.take_along_axis(d['loss'][:,w],active,axis=-1)
        return active,known,mismatch,np.minimum(3.,10*loss)
    diff = np.logical_or.reduce([x!=y for x,y in zip(channels(8),channels(9))])
    first = np.where(diff.any(1),diff.argmax(1),-1)
    before = np.where(first<0,48,first)
    common = np.arange(48)[None,:,None]<=before[:,None,:]
    np.testing.assert_array_equal(d['route'][:,8][common],d['route'][:,9][common])
    print('W8/9 first unequal feedback, raw versus visible, differing entries by policy:',
          (first!=z['feedback']).sum(0).tolist())
    print('W8/9 route agreement through visible feedback, comparisons',int(common.sum()))
    return first


def run(root,out):
    summary = json.loads((out/'summary.json').read_text())
    for panel in ('test','confirm'):
        path = root/(panel+'.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==summary['inputs'][path.name]
        with np.load(path,allow_pickle=False) as raw:
            d = dict(raw)
        tape(d,panel)
        print(panel,'W0, W6, W7 switches, source tapes and memory proposals verified')
        with np.load(out/path.name,allow_pickle=False) as z:
            input_timing(d,z)


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B visibility23.py LIFE_RESULTS OWN_RESULTS')
    run(Path(sys.argv[1]),Path(sys.argv[2]))
