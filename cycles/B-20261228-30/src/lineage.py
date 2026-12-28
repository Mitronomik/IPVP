"""Fixed cohort, no selection on 29 or 29A."""
from pathlib import Path
import sys,csv,hashlib
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'B-20261228-29'
sys.path.insert(0,str(P/'src'))
from registry import digest
from apparatus import read,save,same
from run29 import draw,view,KEYS,forward
from neural import Adam

with (P/'audit/cohort.csv').open() as f:
    ROWS=[dict(group=r['group'],origin=r['origin'],parent=int(r['seed']),seed=1000000+int(r['seed']))
          for r in csv.DictReader(f)]

def source(row): return P/f"artifacts/encode_{row['parent']}.zip"
def path(row): return ROOT/f"artifacts/world_{row['seed']}.zip"

if __name__=='__main__':
    manifest={l.split('  ')[1]:l.split('  ')[0] for l in (ROOT.parents[1]/'SHA256SUMS').read_text().splitlines()}
    paths=[P/'audit/cohort.csv',P/'decision.md',P/'results/diagnostic_summary.csv',P/'src/registry.py',
           P/'src/run29.py',P/'src/score29.py',ROOT.parent/'B-20261228-21/src/neural.py',
           ROOT.parent/'B-20261228-15/src/apparatus.py',*map(source,ROWS)]
    assert len(set(paths))==len(paths)==32
    with (ROOT/'audit/parents.sha256').open('x') as out:
        for p in paths:
            sha=digest(p)
            assert sha==manifest[str(p.relative_to(ROOT.parents[1]))]
            print(sha,' ../'+str(p.relative_to(ROOT.parent)),file=out)
    with (ROOT/'audit/cohort.csv').open('x') as out:
        w=csv.DictWriter(out,fieldnames=ROWS[0],lineterminator='\n')
        w.writeheader()
        w.writerows(ROWS)
