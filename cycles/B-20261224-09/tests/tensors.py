"""Index exact uncompressed NumPy records for every training checkpoint."""
import csv,hashlib,zipfile
from pathlib import Path
rows=[]
for path in sorted(Path('artifacts').glob('learn_*.zip'))+sorted(Path('long/artifacts').glob('fit_*.zip')):
    with zipfile.ZipFile(path) as z:
        group=[k for k in sorted(z.namelist()) if set(k.split('/'))&{'net','brain','plan'}]
        assert len(group)==(36 if 'learn_' in path.name else 24)
        for k in group:rows.append([str(path),k,hashlib.sha256(z.read(k)).hexdigest()])
assert len(rows)==1140
with open('audit/weights.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['archive','field','sha256']);w.writerows(rows)
