from pathlib import Path
import hashlib,csv
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'B-20261228-24'
OLD=ROOT.parent/'B-20261228-15'
def parents():
    with (P/'audit/cohort.csv').open() as f:
        return [dict(group=r['group'],origin=r['origin'],parent=int(r['seed']),seed=int(r['seed'])+1000000)
                for r in csv.DictReader(f)]
POOL=parents()
if __name__=='__main__':
    assert len(POOL)==24 and sum(x['group']=='pilot' for x in POOL)==7
    paths=[P/'audit/cohort.csv',P/'decision.md',P.parent/'B-20261228-21/src/neural.py',OLD/'src/apparatus.py']
    with open('audit/cohort.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=POOL[0].keys(),lineterminator='\n');w.writeheader()
        for r in POOL:
            w.writerow(r)
            paths.append(P/f"artifacts/run_{r['parent']}.zip")
    prev=dict(line.split('  ')[::-1] for line in (ROOT.parents[1]/'SHA256SUMS').read_text().splitlines())
    with open('audit/parents.sha256','w') as f:
        for p in paths:
            v=hashlib.sha256(p.read_bytes()).hexdigest()
            assert prev[str(p.relative_to(ROOT.parents[1]))]==v
            print(v,' ../'+str(p.relative_to(ROOT.parent)),file=f)
