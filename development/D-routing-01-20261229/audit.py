"""Re-run the selected route alone and summarize trace differences (post hoc)."""
import argparse
import hashlib
import io
import csv
import json
from itertools import islice
from pathlib import Path
from unittest.mock import patch
import numpy as np
from routing import restore, deploy, DEV, Window
from trial_route import SERIES, TRAIN, stream, code
from analysis import pairs


def check_sources():
    rows = Path(__file__).with_name('sources.sha256').read_text().splitlines()
    for row in rows:
        digest, name = row.split('  ')
        assert digest == hashlib.sha256((DEV / name).read_bytes()).hexdigest(), name
    print(len(rows), 'imported files verified')


def audit(path, write):
    check_sources()
    counts = []
    results = io.StringIO(newline='')
    writer = csv.writer(results, lineterminator='\n')
    writer.writerow(['series', 'life', 'exam_task', 'target', 'route', 'R_error',
                     'J_error', 'S_error', 'gate_error', 'strict', 'changed_set', 'check_cost'])
    method = Window.scores

    def counted(w, choices):
        counts.append(len(choices))
        return method(w, choices)

    summary = json.loads((path / 'summary.json').read_text())['series']
    total = []
    libraries = set()
    for s in SERIES:
        with np.load(path / f'{s}.npz', allow_pickle=False) as f:
            a = dict(f)
        panel = []
        for i in range(10):
            library = a['books'][i, 2].tolist()
            for words in a['books'][i]:
                libraries.add(tuple(sorted(words)))
            seed = int(a['seeds'][i, 2])
            net, gate = restore(a, i)
            earlier = set(pairs(a['laws0'][i])) | set(pairs(a['laws1'][i]))
            for t, (kind, truth, x, y, target) in enumerate(islice(stream(seed, library), TRAIN, None)):
                with patch.object(Window, 'scores', counted):
                    g, r, cost = deploy(library, x[:48], y[:48], net, gate)
                assert a['chosen'][i, t, 0] == r
                np.testing.assert_array_equal(code(g.keys, library), a['active'][i, t, r])
                assert cost == a['cost'][i, t, r]
                mse = np.mean((g.predict(x[64:]) - target)**2)
                assert abs(mse - a['mse'][i, t, r]) < 1e-12
                changed = set(a['ids'][i, t, r]) != set(a['ids'][i, t, 0])
                writer.writerow([s,i,t+1,('single','pair','absent','noise')[kind],'RJS'[r],
                                 *a['mse'][i,t],mse,int(a['strict'][i,t,r]),int(changed),cost])
                if kind != 1:
                    continue
                repeated = tuple(sorted(k for k,_ in truth)) in earlier
                errors = a['mse'][i, t]
                panel.append([*errors, mse, repeated, changed, a['strict'][i,t,r],
                              np.max(errors) - np.min(errors) > 1e-10,
                              a['strict'][i,t,0], a['both'][i,t,r]])
        m = np.array(panel)
        assert len(m) == 240
        assert np.isclose(m[:,3].mean(), summary[str(s)]['cases']['pair']['gate']['mse'])
        total.append(m)
    assert len(libraries) == 90
    assert counts == [61]*2160
    data = results.getvalue().encode()
    file = path / 'tasks.csv'
    if write:
        with file.open('xb') as f:
            f.write(data)
    else:
        assert data == file.read_bytes()
    print('90 unique libraries, 2160 isolated window calls x 61 graphs verified')
    m = np.concatenate(total)
    print('Pair MSE for R, J, S, gate', m[:, :4].mean(0))
    print('Pair tasks seen, set changed, strict, any MSE contrast, strict_R, both_gate',
          m[:, 4:].sum(0).astype(int))
    fresh = m[m[:,4]==0]
    print('Excluding pair sets observed in training', len(fresh), fresh[:,:4].mean(0))
    print('Gain vs R >1e-10 / loss >1e-10', (m[:,0]-m[:,3]>1e-10).sum(),
          (m[:,3]-m[:,0]>1e-10).sum())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--write',action='store_true')
    if not __debug__:
        raise ValueError('Run without -O')
    args = parser.parse_args()
    audit(args.folder,args.write)
