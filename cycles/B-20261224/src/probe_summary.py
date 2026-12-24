from pathlib import Path
from analysis import stats,write,read
import sys,json
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('probe')
rows=sum([read(f) for f in sorted(src.glob('probe_*/eval.csv'))],[])
write(src/'all.csv',rows)
info={str(c):{k:stats([float(r[k]) for r in rows if float(r['cost'])==c]) for k in list(rows[0])[2:]} for c in (.02,.06)}
with (src/'summary.json').open('x') as out:json.dump(info,out,indent=2)
costs=[]
for f in sorted(src.glob('probe_*/active.json')):
 r=json.loads(f.read_text());costs.append({k:r[k] for k in ['task','role','seed','world','steps','batch','seconds','status']})
write(src/'runs.csv',costs)
