"""Descriptive means and sensor diagnostics, after the registered analysis."""
import csv
from pathlib import Path
import sys
import numpy as np


def main(base):
    with (base/'metrics.csv').open() as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0])[3:]
    print('mode policy', *fields)
    for mode in ('change', 'stable'):
        for name in ('net', 'half', 'coin', 'empty', 'swapped', 'A', 'B', 'I', 'C', 'L'):
            block = [r for r in rows if r['mode'] == mode and r['policy'] == name]
            assert len(block) == 13
            print(mode, name, *('%.7f' % np.mean([float(r[k]) for r in block])
                                if block[0][k] else '-' for k in fields))
    counts = np.zeros(4, int)
    marks = []
    for key in range(850501, 850514):
        with np.load(base/f'events_{key}.npz', allow_pickle=False) as d:
            paid = d['buy']
            post = np.arange(192) >= d['S'][:, None]
            counts += [paid.size, paid.sum(), len(paid), ((paid & post).sum(1) < 32).sum()]
            row = []
            for name in ('I', 'C'):
                right = d[name][paid] == d['phase'][paid]
                match = d[name][paid] == d['L'][paid]
                row.extend([np.mean((right == a) & (match == b)) for a in range(2) for b in range(2)])
            marks.append(row)
    print('total steps, paid, lives, lives with <32 purchases after S:', *counts)
    print('paid rate %.7f' % (counts[1]/counts[0]))
    print('potential outcomes on paid steps, each sensor: miss/different, miss/same, hit/different, hit/same')
    for name, row in zip(('I', 'C'), np.mean(marks, axis=0).reshape(2, 4)):
        print(name, *('%.7f' % v for v in row))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
