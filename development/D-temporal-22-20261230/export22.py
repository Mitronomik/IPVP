"""Human-readable paired tests, forecast targets, decisions and complete post-switch runs."""
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import numpy as np


def write(folder, name, columns, rows):
    buf = StringIO()
    table = csv.writer(buf, lineterminator='\n')
    table.writerow(columns)
    for row in rows:
        assert len(row) == len(columns)
        table.writerow(row)
    data = buf.getvalue().encode('utf-8')
    if name.endswith('.gz'):
        data = gzip.compress(data, mtime=0)
    (folder/name).write_bytes(data)
    print(name,len(rows),'rows')


def export(root, out, dest):
    dest.mkdir(exist_ok=False)
    summary = json.loads((out/'summary.json').read_text())
    horizons = summary['horizons']
    versions = summary['versions']
    columns = 'panel series line width'.split()
    runs, predictions, paired, scores, tests = [], [], [], [], []
    measures = 'mse bias zero one repeated four legacy nonzero right_sign'.split()
    stats = 'mean low high p holm positive negative passed'.split()
    for panel in ('test','confirm'):
        path = root/(panel+'.npz')
        assert sha256(path.read_bytes()).hexdigest()==summary['inputs'][path.name]
        with np.load(path,allow_pickle=False) as raw:
            d = {k:raw[k][:,0] for k in ('action','route','cause','cue','target','proposal')}
            d['width'] = raw['width']
            d['seeds'] = raw['seeds']
        with np.load(out/(panel+'.npz'),allow_pickle=False) as source:
            z = dict(source)
        np.testing.assert_array_equal(d['seeds'],z['seeds'])
        def identity(i):
            return [panel,*d['seeds'][i],d['width'][i]]
        for k,(i,start,stop,old,new) in enumerate(z['runs']):
            def chain(field,j=None):
                values = d[field][i,start:stop]
                return ' '.join(map(str, values if j is None else values[:,j]))
            for j,policy in enumerate(summary['modes']):
                runs.append([*identity(i),policy,start,stop,old,new,d['action'][i,start-1,j],
                             chain('route',j),chain('action',j),chain('target'),
                             z['bill'][k,j],z['frozen'][k,j],*z['flags'][k,j].astype(int)])
        for i in range(len(d['seeds'])):
            for j,version in enumerate(versions):
                k = summary['modes'].index(version)
                paired.append([*identity(i),version,z['useful'][i,k],z['J'][i,k],*z['contrast'][i,j]])
            for step in range(36):
                t = step+1
                predictions.append([*identity(i),t,int(z['high'][i,step]),int(z['switched'][i,step]),
                                    d['cause'][i,t],d['cue'][i,t],d['action'][i,t-1,0],
                                    d['proposal'][i,t,1],int(z['unchanged_action'][i,step]),
                                    d['route'][i,t,0],d['action'][i,t,0],
                                    z['legacy'][i,step],*z['delta'][i,step],*z['forecast'][i,step].ravel()])
        for name,model in summary[panel]['models'].items():
            for subset,s in model['scores'].items():
                for h in horizons:
                    r = s.get(str(h),{})
                    scores.append([panel,name,subset,s['events'],s['lines'],h,*[r.get(k,'') for k in measures]])
            for family in ('main','controls'):
                for label,row in model[family].items():
                    tests.append([panel,name,family,label,row['lines'],
                                  *[row[k] for k in stats],*row['series']])
    write(dest,'segments.csv.gz',columns+
          'mode start stop old_cause cause entry routes actions targets bill frozen'.split()+summary['fields'],runs)
    write(dest,'forecasts.csv.gz',columns+
          't high switched cause cue entry proposed same route action H21'.split()+
          ['delta_'+str(h) for h in horizons]+[v+'_'+str(h) for h in horizons for v in versions],predictions)
    write(dest,'lines.csv',columns+['model','useful','J']+summary['contrasts'],paired)
    write(dest,'scores.csv','panel model subset events lines horizon'.split()+measures,scores)
    write(dest,'tests.csv','panel model family contrast lines'.split()+stats+
          ['series1','series2','series3','series4'],tests)


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B export22.py LIFE_RESULTS OWN_RESULTS NEW_TABLES')
    export(*map(Path,sys.argv[1:]))
