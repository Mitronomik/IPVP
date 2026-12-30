"""Aggregate audited studies without pooling their test samples."""
import json
from pathlib import Path
import sys


def load(root,folder='results'):
    return json.loads((root/folder/'summary.json').read_text())


def scores(tests):
    return {'passed':sum(v['passed'] for v in tests.values()),'required':len(tests)}


def collect(roots):
    life,route,time,depth = map(load,roots)
    matched = load(roots[0],'matched')
    studies = {}
    for key,source,main,extra in [
        ('Life-H15',life,life['main'],life['controls']),
        ('D-routing-15',route,*[{k:route['tests'][k] for k in route[n]} for n in ('main','extra')]),
        ('D-temporal-15',time,time['pair']['tests'],time['all']['tests']),
        ('B-depth-15',depth,depth['families']['main'],depth['families']['practical'])]:
        studies[key] = dict(primary=source['primary'],practical=source['practical'],
                            main=scores(main),additional=scores(extra))
    base = life['policies']
    pair = matched['policies']
    return dict(studies=studies,main_line_count=48,main_contexts=240,additional_line_count=72,
                additional_contexts=360,primary=life['primary'],practical=life['practical'],
                main_choices=life['choices'],six_alternatives=life['against_six'],
                net_actions=base['net']['counts'],main_effects=life['main'],practical_effects=life['controls'],
                savings_vs_growth=1-base['net']['charged']/base['grow']['charged'],
                twins=life['twins'],diagnostic=dict(passed=matched['support'],checks=scores(matched['tests']),
                gains=matched['tests'],before=pair['original'],after=pair['adjusted'],
                improvement=1-pair['adjusted']['loss']/pair['original']['loss'],
                contribution=json.loads((roots[0]/'decomposition.json').read_text())))


if __name__=='__main__':
    print(json.dumps(collect(list(map(Path,sys.argv[1:]))),indent=2,allow_nan=False))
