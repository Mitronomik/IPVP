"""SHA-256 of exact NumPy tensor records (header included) by checkpoint."""
from pathlib import Path
import hashlib,zipfile,csv
archives=sorted(Path('artifacts').glob('train_*.zip'))+sorted(Path('link/artifacts').glob('paired_*.zip'))
rows=[]
for path in archives:
    with zipfile.ZipFile(path) as z:
        sub=[k for k in sorted(z.namelist()) if set(k.split('/'))&{'mem','head','router','memory'}]
        assert len(sub)==(60 if 'paired' in path.name else 30)
        for k in sub:rows.append((str(path),k,hashlib.sha256(z.read(k)).hexdigest()))
assert len(rows)==1440
with open('audit/weights.csv','w',newline='') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow(['archive','tensor','sha256']);out.writerows(rows)
