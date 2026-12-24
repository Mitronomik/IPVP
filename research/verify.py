"""Verify the publication and (optionally) the downloaded release. Python >= 3.11."""
from pathlib import Path
import csv,gzip,hashlib,sys,zipfile
root=Path(__file__).resolve().parent
def check(folder,manifest):
    rows=manifest.read_text(encoding="utf-8").splitlines()
    if not rows: raise ValueError('empty manifest')
    for line in rows:
        digest,rel=line.split("  ",1)
        p=folder/rel
        if not p.resolve().is_relative_to(folder) or p.resolve()!=p: raise ValueError(rel)
        with p.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError(rel)
    print(manifest.name,len(rows),'files OK')
check(root,root/'SHA256SUMS')
with zipfile.ZipFile(root/'GRU-20.zip') as archive:
    with (root/'weights.csv').open() as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=140 or len({r['name'] for r in rows})!=140:raise ValueError('weights')
    for row in rows:
        if hashlib.sha256(archive.read(row['name'])).hexdigest()!=row['sha256']:raise ValueError(row['name'])
print('20 GRU configurations, 140 tensors OK')
with (root/'archives.csv').open() as f:
    parts=list(csv.DictReader(f))
for entry in parts:
    if entry['destination']!='git': continue
    name=entry['name']
    files=sorted((root/'data').glob(name+'.part*')) or [root/'data'/name]
    h=hashlib.sha256()
    for path in files:h.update(path.read_bytes())
    if h.hexdigest()!=entry['sha256']:raise ValueError(name)
print('Git archives OK')
if len(sys.argv)>1:
    folder=Path(sys.argv[1]).resolve()
    check(folder,root/'releases.sha256')
    with gzip.open(folder/'files.csv.gz','rt',encoding='utf-8',newline='') as f:
        entries=list(csv.DictReader(f))
    if len(entries)!=sum(int(r['members']) for r in parts):raise ValueError('member count')
    if len(sys.argv)>2:
        out=Path(sys.argv[2]).resolve()
        for row in entries:
            p=out/row['source_path']
            if p.resolve()!=p or not p.is_relative_to(out):raise ValueError(p)
            with p.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=row['sha256']:raise ValueError(p)
        print(len(entries),'extracted files OK')
else:
    print('Release files were not checked. Supply the download directory to include them.')
