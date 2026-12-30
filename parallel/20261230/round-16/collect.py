"""Summarize paired studies without counting the same line four times."""
import json
from pathlib import Path
import sys


def collect(roots):
    names = ('Life-H16','D-routing-16','D-temporal-16','B-depth-16')
    data = [json.loads((root/'results'/'summary.json').read_text()) for root in roots]
    def score(family):
        return dict(passed=sum(r['passed'] for r in family.values()),required=len(family))
    studies = {k:dict(primary=d['primary'],practical=d['practical'],
                      main=score(d['main']),controls=score(d['controls']))
               for k,d in zip(names,data,strict=True)}
    return dict(lines=96,scenarios_per_line=8,studies=studies,life=data[0])


if __name__=='__main__':
    print(json.dumps(collect(list(map(Path,sys.argv[1:]))),indent=2,allow_nan=False))
