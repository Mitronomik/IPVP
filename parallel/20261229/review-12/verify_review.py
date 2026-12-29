"""Check review artifacts, exact input versions and recorded effects."""
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.parse

import audit


def sources(folder, use_git):
    with (folder/'sources.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len({r['branch'] for r in rows}) == 7
    assert len({r['id'] for r in rows}) == len({r['path'] for r in rows}) == len(rows)
    paths = {r['id']: r for r in rows}
    assert all(f'B{i}' in paths for i in range(1,48))
    assert all(f'Invest{i}' in paths for i in range(1,20))
    assert all(f'Open{i}' in paths for i in range(3,35))
    assert all(f'{line}-{i:02}' in paths for i in range(1,12)
               for line in ['B-depth', 'D-routing', 'D-temporal'])
    for r in rows:
        rev, name = r['revision'], r['path']
        for field in ('revision','blob'):
            assert re.fullmatch('[a-f0-9]{40}', r[field])
        assert '..' not in Path(name).parts and not Path(name).is_absolute()
        prefix = 'https://github.com/Mitronomik/IPVP/blob/'
        assert urllib.parse.unquote(r['url']) == prefix + rev + '/' + name
        if use_git:
            actual = subprocess.check_output(
                ['git','rev-parse','--verify',rev+':'+name], cwd=folder, text=True).strip()
            if actual != r['blob']:
                raise ValueError('Different source '+name)
    urls = {r['url'] for r in rows}
    for path in folder.glob('*.md'):
        for loc in re.findall(r'\]\(([^)]+)\)', path.read_text('utf-8')):
            if loc.startswith('https://'):
                assert loc in urls, loc
            else:
                assert (folder/loc).is_file(), loc
    return len(rows)


def crosscheck(report):
    t = report['D-temporal-11']
    assert t['different_answer'] - t['fixed'] - t['spoiled'] == 42
    assert t['fixed'] - t['spoiled'] == 111
    for series in ('D-routing-08', 'D-routing-11'):
        a = report[series]
        assert a['pair_windows'] == a['no_candidate'] + a['accepted']['total'] + a['rejected']['total']
        for key in ('accepted','rejected'):
            b = a[key]
            assert b['total'] == b['unchanged'] + b['better'] + b['worse']
        assert a['brier_accepted_changed']['half'] == 0.25
    d = report['B-depth-11']
    for world in ('base','held'):
        for h in (128,4096):
            row = d[f'{world}_{h}']
            assert row['bought'] == sum(row[f'realized_{s}_bought'] for s in ('positive','negative','equal'))
            assert row['cases'] == 624
    assert d['held_4096']['realized_positive_skipped'] == 148


def main(args):
    if not __debug__ or len(args) not in (0,4):
        raise SystemExit('python3 -B verify_review.py [ROUTE11 TIME11 DEPTH11 ROUTE8]')
    root = audit.HERE
    print('Manifest:', audit.v.check(audit.v.local(root)), 'entries')
    n = sources(root, not args)
    print(n, 'source files, 7 branches. Git objects checked:', not args)
    report = audit.audit(args)
    expected = json.loads((root/'audit.json').read_text('utf-8'))
    crosscheck(report)
    if not audit.v.compare(report,expected):
        raise ValueError('Recomputed counts or estimates differ')
    print('D-routing-08, D-routing-11, D-temporal-11 and B-depth-11 match audit.json')


if __name__ == '__main__':
    main(sys.argv[1:])
