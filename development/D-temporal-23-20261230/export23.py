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



def export(root,out,dest):
    dest.mkdir(exist_ok=False)
    summary = json.loads((out/'summary.json').read_text())
    prefix = 'panel series line width'.split()
    runs,sources,lines,feedback,tests = [],[],[],[],[]
    measures = ('spent paused bought from_boundary delay changed_at after_change '
                'conflict_ready after_conflict').split()
    stats = 'mean low high p holm positive negative passed'.split()
    for panel in ('test','confirm'):
        path = root/(panel+'.npz')
        assert sha256(path.read_bytes()).hexdigest()==summary['inputs'][path.name]
        with np.load(path,allow_pickle=False) as raw:
            d = dict(raw)
        with np.load(out/path.name,allow_pickle=False) as saved:
            z = dict(saved)
        np.testing.assert_array_equal(d['seeds'],z['seeds'])
        def identity(i):
            return [panel,*z['seeds'][i],d['width'][i]]
        def tape(field,i,w,start,stop,j=None):
            data = d[field][i,w,start:stop]
            return ' '.join(map(str,data[:,j] if j is not None else data))
        for r,(i,start,stop,old,new,v) in enumerate(z['runs']):
            for j,name in enumerate(summary['modes']):
                prev = d['action'][i,0,v-1,j] if v>=0 else -1
                runs.append([*identity(i),name,start,stop,old,new,v,prev,
                             tape('cue',i,0,start,stop),tape('route',i,0,start,stop,j),
                             tape('action',i,0,start,stop,j),tape('target',i,0,start,stop),
                             z['first_hit'][r,j],z['first_probe'][r,j],z['first_stable'][r,j],
                             z['bill'][r,j],z['frozen'][r,j],*z['flags'][r,j].astype(int)])
        for i in range(len(d['seeds'])):
            lines.append([*identity(i),z['counts'][i],z['ticks'][i],*z['contrast'][i]])
            for j,name in enumerate(summary['modes']):
                feedback.append([*identity(i),name,d['switch'][i],z['feedback'][i,j],
                                 z['available'][i,j],z['quiet_delay'][i,j],z['hidden_delay'][i,j],
                                 tape('route',i,8,0,48,j),tape('route',i,9,0,48,j)])
                for p,event in enumerate(('drop','recovery')):
                    g = z['bounds'][i,p]
                    for side,w in enumerate(summary['pairs'][p]):
                        sources.append([*identity(i),name,event,'LH'[side],w,g,z['anchor'][i,p],
                            *[int(z[k][i,p,side,j]) for k in measures],z['response'][i,p,j],
                            tape('cue',i,w,g-1,g+12),tape('route',i,w,g-1,g+12,j)])
        for family in ('main','controls'):
            for label,row in summary[panel][family].items():
                tests.append([panel,family,label,row['lines'],*[row[k] for k in stats],*row['series']])
    write(dest,'segments.csv.gz',prefix+
          ('mode start stop old_cause cause signal entry cues routes actions targets '
           'first_hit first_probe first_stable bill frozen').split()+summary['fields'],runs)
    write(dest,'sources.csv.gz',prefix+'mode event side world boundary anchor'.split()+
          measures+'response cues routes'.split(),sources)
    write(dest,'lines.csv',prefix+['segments','ticks']+summary['contrasts'],lines)
    write(dest,'feedback.csv.gz',prefix+
          'mode switch feedback available quiet_delay hidden_delay quiet_routes hidden_routes'.split(),feedback)
    write(dest,'tests.csv','panel family contrast lines'.split()+stats+
          ['series1','series2','series3','series4'],tests)


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B export23.py LIFE_RESULTS OWN_RESULTS NEW_TABLES')
    export(*map(Path,sys.argv[1:]))
