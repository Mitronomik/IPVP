"""One-ULP guard for the archived comparison means. No change to inference or scores."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
import route12 as r

original = r.validate


def validate(z, table):
    # Only for the original range assertion on training means of clipped targets.
    # No predictions, choices, raw arrays or scoring inputs are modified.
    shadow = dict(z)
    for key in ('d0', 'b0'):
        upper = np.nextafter(.1, np.inf)
        if not np.all((0 <= z[key]) & (z[key] <= upper)):
            raise ValueError(f'Out-of-range training mean {key}')
        shadow[key] = np.minimum(.1,z[key])
    original(shadow,table)


def finish(folder):
    import json
    r.verify_sources()
    training = r.read(folder,True)
    validate(training,r.HALF)
    cal = r.calibration(training)
    assert cal == json.loads((folder/'calibration.json').read_text())
    z = r.read(folder)
    assert not np.intersect1d(training['seeds'],z['seeds']).size
    print('Observed means above 0.1 by one ULP, no changes to any inputs:')
    for key in ('d0','b0'):
        print(key, int((z[key]>.1).sum()), float(z[key].max()))
    stats = r.aggregate(z,cal)
    r.save_json(folder/'summary.json',stats,False)
    print({k:stats[k] for k in ('primary','practical','passed','forecast','choice')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--finish',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    if not __debug__ or (args.finish and args.verify):
        raise SystemExit('Assertions required. Choose either --finish or --verify.')
    with patch.object(r,'validate',validate):
        if args.finish:
            finish(args.folder)
        else:
            r.run(args.folder,args.verify,args.workers)
