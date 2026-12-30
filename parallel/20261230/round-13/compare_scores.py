"""Cross-check registered tests against the independently evaluated records."""
import csv
import json
from pathlib import Path
from recheck import agree, PRACTICAL


def compare_scores(scores,dirs):
    r,t,d = [json.loads((Path(p)/'results'/'summary.json').read_text()) for p in dirs]
    route,time,depth=[scores[name] for name in ('D-routing-13','D-temporal-13','B-depth-13')]
    for own,other,extra in [(r,route,('coverage',)),(t,time,('null_ok','meaningful','transfer')),
                            (d,depth,('replicated','archive','probes'))]:
        for k in ('primary','practical')+extra:
            assert own[k]==other[k],k
    for name,row in route['gains'].items():
        x = r['gains'][name]
        agree([row['low'],row['high']],x['ci95'])
        agree(row['by_series'],x['by_series'])
        for key in ('mean','p'):
            agree(row[key],x[key])
        if 'holm' in row:
            agree(row['holm'],x['holm'])
            assert row['passed']==x['significant']
    for name,counts in route['effects'].items():
        for key,value in counts.items():
            assert r['effects'][name][key]==value
    assert route['multi']==r['alternatives']['available']
    assert route['safety']==[r['safety'][k] for k in ('single','pair','absent','noise')]
    with (Path(dirs[1])/'results'/'lines.csv').open() as stream:
        lines = list(csv.DictReader(stream))
    ties = {}
    for world,table in time['estimates'].items():
        ref = t['worlds'][world]
        assert set(table)==set(ref['estimates'])
        for k,row in table.items():
            # The frozen implementation subtracts rates. Integer hit differences
            # preserve exact ties. Reconcile both definitions at line level.
            archived = [(int(r['seed']),float(r[k])) for r in lines if r['world']==world]
            assert [i for i,v in archived]==list(range(1201301,1201314))
            assert sum(v>0 for i,v in archived)==ref['estimates'][k]['positive']
            assert sum(v>0 for v in row['paired'])==row['positive']
            for (seed,x),y in zip(archived,row['paired'],strict=True):
                agree(x,y)
                if (x>0)!=(y>0) or (x<0)!=(y<0):
                    assert y==0 and abs(x)<=2e-16
                    ties[world,k,seed] = x
            for field in ('mean','low','high','low90','high90','p'):
                agree(row[field],ref['estimates'][k][field])
            if 'holm' in row:
                x = t['practical_contrasts'][k] if k in PRACTICAL else ref['contrasts'][k]
                agree(row['holm'],x['p_holm'])
                assert row['passed']==x['passed']
    assert set(ties)=={('strong','noise_vs_rule',1201306),('weak','stay_vs_w4',1201301),
                      ('weak','stay_vs_w32',1201301),('null','all_vs_w12',1201303)}
    for name,table in depth['families'].items():
        assert set(table)==set(d['families'][name])
        for k,row in table.items():
            x = d['families'][name][k]
            for field in ('mean','low','high','p'):
                agree(row[field],x[field])
            agree(row['holm'],x['adj'])
            assert row['passed']==x['passed']
    return True
