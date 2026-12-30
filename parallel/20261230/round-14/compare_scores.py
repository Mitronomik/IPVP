"""Cross-check raw recomputation against every branch summary."""
from pathlib import Path
import json
import numpy as np


def match(source,actual,path=''):
    if isinstance(source,dict):
        for k,v in source.items():
            match(v,actual[k],path+'/'+k)
    elif isinstance(source,list):
        for i,(a,b) in enumerate(zip(source,actual,strict=True)):
            match(a,b,path+'/'+str(i))
    elif isinstance(source,bool):
        if source is not actual:
            raise ValueError(path)
    else:
        np.testing.assert_allclose(actual,source,rtol=0,atol=1.e-10,err_msg=path)


def compare_scores(s,dirs):
    r,t,d,l = [json.loads((Path(z)/'results'/'summary.json').read_text()) for z in dirs]
    route,time,depth,life = (s[k] for k in ('D-routing-14','D-temporal-14','B-depth-14','Life-H14'))
    for row in r['tests'].values():
        row['low'],row['high'] = row.pop('ci95')
        row['series_won'] = row.pop('wins')
        if 'significant' in row:
            row['passed'] = row.pop('significant')
    match(r,route)
    for k in ('primary','practical','transfer','null_ok'):
        match(t[k],time[k],k)
    for w,world in t['worlds'].items():
        table = time['estimates'][w]
        match(world['estimates'],table,w)
        match([world['coverage'][k] for k in ('useful','different')],time['coverage'][w])
        contrasts = dict(world.get('contrasts',{}))
        if w=='strong':
            contrasts.update(t['practical_contrasts'])
        for key,stats in contrasts.items():
            match(dict(holm=stats['p_holm'],passed=stats['passed']),table[key],key)
    d['families']['primary'] = d['families'].pop('main')
    for section in d['families'].values():
        for row in section.values():
            row['holm'] = row.pop('adj')
    match(d,depth)
    for key in ('primary','practical','guard'):
        match(l[key],life[key],key)
    match(l['totals'],life['counts'])
    for k,v in l['tests'].items():
        v['series_won'] = sum(x>0 for x in v.pop('by_series'))
        match(v,life['tests'][k],k)
    a = life['averages']
    for k,v in l['means'].items():
        if k.endswith('_loss'):
            m = k[:-5]
            match(v,a[m+'_mse']+5.e-10*a[m+'_mac'],k)
        else:
            match(v,a[k.replace('_error','_mse')],k)
