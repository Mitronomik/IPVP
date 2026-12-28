from pathlib import Path
import csv,hashlib
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'B-20261228-25'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
with (P/'audit/cohort.csv').open() as f:
    POOL=[dict(group=r['group'],origin=r['origin'],parent=int(r['seed']),seed=int(r['seed'])+1000000)
          for r in csv.DictReader(f)]
def source(row):
    return P/f"artifacts/learned_{row['parent']}.zip"
if __name__=='__main__':
    assert len(POOL)==24
    paths=[P/'audit/cohort.csv',P/'decision.md',P/'src/generate.py',P.parent/'B-20261228-21/src/neural.py',
           P.parent/'B-20261228-15/src/apparatus.py']+list(map(source,POOL))
    prior={l.split('  ')[1]:l.split('  ')[0] for l in (ROOT.parents[1]/'SHA256SUMS').read_text().splitlines()}
    with open('audit/cohort.csv','x') as f:
        w=csv.DictWriter(f,fieldnames=POOL[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(POOL)
    with open('audit/parents.sha256','x') as f:
        for path in paths:
            digest=sha(path)
            assert digest==prior[str(path.relative_to(ROOT.parents[1]))]
            print(digest,' ../'+str(path.relative_to(ROOT.parent)),file=f)
