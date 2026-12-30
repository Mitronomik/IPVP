"""Non-mutation and inert-field test run after the summary is frozen."""
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import numpy as np
import route12 as r
import finalize12 as fix


def check(folder):
    assert __debug__
    source = r.read(folder)
    table = json.loads((folder/'calibration.json').read_text())
    target = json.loads((folder/'summary.json').read_text())
    backup = {k:a.copy() for k,a in source.items()}
    for key in ('d0','b0'):
        vals = source[key]
        high = vals > .1
        assert np.all(vals[high] == np.nextafter(.1,np.inf))
        print(key, int(high.sum()), 'one-ULP entries, maximum', float(vals.max()))
    with patch.object(r,'validate',fix.validate):
        result = r.aggregate(source,table)
    assert result==target
    for k,x in backup.items():
        np.testing.assert_array_equal(x,source[k], strict=True)
    for field in ('d0','b0'):
        # Exercise the original validator, deliberately removing both auxiliary
        # fields' tiny excursions from a disposable copy, then zeroing one field.
        copy = dict(source)
        for k in ('d0','b0'):
            copy[k] = np.minimum(source[k],.1)
        copy[field] = np.zeros_like(copy[field])
        assert r.aggregate(copy,table)==target
    print('All original arrays unchanged, summary identical under both negative controls.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    check(p.parse_args().folder)
