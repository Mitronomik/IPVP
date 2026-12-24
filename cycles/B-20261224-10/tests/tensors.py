"""Index NPY data bytes including array headers, with a pointer to the source brain."""
from pathlib import Path
import csv,hashlib,zipfile,json
rows=[]
def record(path,z,key):rows.append([str(path),key,hashlib.sha256(z.read(key)).hexdigest()])
for path in sorted(Path('artifacts').glob('learn_*.zip')):
    with zipfile.ZipFile(path) as z:
        group=[k for k in sorted(z.namelist()) if k.startswith(('adapt/','optics/'))]
        assert len(group)==36
        for k in group:record(path,z,k)
        src=Path('../B-20261224-09/artifacts')/json.loads(z.read('metadata.json'))['source']
        with zipfile.ZipFile(src) as old:
            group=[k for k in sorted(old.namelist()) if k.startswith('brain/2200/')]
            assert len(group)==6
            for k in group:record(src,old,k)
assert len(rows)==882
with open('audit/weights.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['archive','field','sha256']);w.writerows(rows)
