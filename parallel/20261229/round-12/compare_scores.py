"""Cross-check the reports using metrics recomputed from each experiment's primary data."""
import json
from pathlib import Path
from recheck import agree


def compare_scores(scores,dirs):
    r,t,d = [json.loads((Path(p)/'results'/'summary.json').read_text()) for p in dirs]
    route,time,depth=[scores[name] for name in ('D-routing-12','D-temporal-12','B-depth-12')]
    for name in ('primary','practical','transfer','meaningful','null_ok'):
        assert t[name] == time[name], name
    for w in ('strong','weak','null'):
        ref=t['worlds'][w]
        for k,item in time['estimates'][w].items():
            for field in ('mean','low','high','low90','high90'):
                if k in ref['estimates']:
                    agree(item[field],ref['estimates'][k][field])
            if 'holm' in item:
                old=t['practical_contrasts'][k] if k.startswith('both_vs_') else ref['contrasts'][k]
                agree(item['holm'],old['p_holm'])
                assert item['passed'] == old['passed']
    for name in ('primary','practical'):
        assert d[name] == depth[name],name
        for key,row in d['families'][name].items():
            x=depth['estimates']['main'][key]
            for field in ('mean','low','high','p'):
                agree(row[field],x[field])
            agree(row['adj'],x['holm'])
            assert row['passed']==x['passed']
    assert bool(depth['mixed_cells'])==d['covered']
    assert r['primary']==route['primary'] and r['passed']==route['practical']
    assert r['practical']==route['practical_family']
    for key in ('accepted','rejected','all'):
        a=r['scores'][key]
        b=route['events'][key]
        assert a['n']==b['total'] and a['changed']==b['better']+b['worse']
    def route_check(a,b):
        agree(a['mean'],b['mean'])
        agree([a['low'],a['high']],b['ci95'])
        agree(a['p'],b['p'])
        if 'holm' in a:
            agree(a['holm'],b['holm'])
            assert a['passed']==b['significant']
    for k,item in route['main'].items():
        family,short=k.split('_')
        row=r['scores']['accepted']['gains'][short] if family=='forecast' else r['gains'][short]
        route_check(item,row)
    for k,item in route['controls'].items():
        route_check(item,r['gains'][k])
    route_check(route['extra'],r['extra']['bypass_vs_A'])
    route_check(route['extra_permutation'],r['extra']['bypass_permutation']['gain'])
    assert route['movable']==r['permutation']['movable']
    assert route['extra_movable']==r['extra']['bypass_permutation']['movable']
    for key,label in (('veto','vetoed'),('bypass','bypass')):
        agree(route['events'][key]['net_if_taken'],r['extra'][label]['net'])
    return True
