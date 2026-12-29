"""Exploratory sensitivity only. Remove each trained selector with both its event blocks."""
from pathlib import Path
import json
import sys
import numpy as np
from recheck import block

KEYS = ('D_early','D_delay','D_late','rise','fall','vs_paired_delay','vs_one_delay',
        'vs_paired_post','vs_w4_all','vs_w12_all','vs_w32_all')


def sensitivity(root):
    path = Path(root)/'results'
    pairs = [[block(path,k+offset) for offset in (0,20000)] for k in range(911101,911114)]
    out = {}
    for w in ('strong','weak','null'):
        out[w] = {}
        for key in KEYS:
            x = np.array([[a[w][key],b[w][key]] for a,b in pairs],float)
            by_line = x.mean(axis=1)
            omit = [np.delete(by_line,j).mean() for j in range(len(x))]
            out[w][key] = dict(minimum=min(omit), maximum=max(omit),
                              both_positive=int((x>0).all(1).sum()),
                              paired_values=x.tolist(),leave_one_out=omit)
    return out


if __name__=='__main__':
    print(json.dumps(sensitivity(sys.argv[1]),indent=2,allow_nan=False))
