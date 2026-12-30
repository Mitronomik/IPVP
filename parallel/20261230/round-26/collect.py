"""Cross-study results on the two primary panels. H26-C is scored separately."""
import json
from pathlib import Path
import sys

NAMES = ['Life-H26','D-routing-26','D-temporal-26','B-depth-26']


def collect(roots):
    reports = [json.loads((Path(r)/'results/summary.json').read_text()) for r in roots]
    studies = {n:s['passed'] for n,s in zip(NAMES,reports,strict=True)}
    data = dict(studies=studies,cohorts={},passed=all(studies.values()))
    for p in ('test','confirm'):
        a,b,c,d = [r[p] for r in reports]
        data['cohorts'][p] = dict(decisions=128*12*8*14,
            primary=[r[p]['primary'] for r in reports], practical=[r[p]['practical'] for r in reports],
            accuracy=a['accuracy'],life_J=a['J'],route=b['counts'],vs_closed=b['main']['closed'],
            joint=c['joint']['full'],joint_closed=c['joint']['closed'],depth_choices=d['counts']['full'],
            depth_J=d['J'],growth=d['available'],omitted=d['omitted'])
    return data


if __name__=='__main__':
    data = collect(sys.argv[1:])
    if data!=json.loads(Path(__file__).with_name('summary.json').read_text()):
        raise ValueError('Different summary')
    print(json.dumps(data,indent=2,allow_nan=False))
