from pathlib import Path
import csv,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'B-20261228-16'
OLD=ROOT.parent/'B-20261228-15'
def cohort():
    rows=[]
    for group in ('pilot','main'):
        for sub in ('','free/'):
            src=P/'results'/sub/group/'criteria.csv'
            for r in csv.DictReader(src.open()):
                g=int(r['seed'])
                o=g-(1200000 if sub else 1000000)
                rows.append(dict(group=group,stratum='16F' if sub else '16',parent=g,prior=o,
                   eligible=int(r['new_method']),seed=g+1000000))
    return rows
pool=[r for r in cohort() if r['eligible']]
if __name__=='__main__':
    rows=cohort()
    assert len(rows)==42 and len(pool)==24 and sum(r['group']=='pilot' for r in pool)==7
    with open('audit/cohort.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    paths={OLD/'src/apparatus.py'}
    for r in rows:
        paths.add(P/'results'/('free' if r['stratum']=='16F' else '')/r['group']/'criteria.csv')
    for r in pool:
        paths.add(P/f"artifacts/fit_{r['parent']}.zip")
        paths.add(OLD/f"artifacts/fit_{r['prior']}.zip")
    prev=dict(line.split('  ')[::-1] for line in (ROOT.parents[1]/'SHA256SUMS').read_text().splitlines())
    with open('audit/parents.sha256','w') as f:
        for p in sorted(paths):
            v=hashlib.sha256(p.read_bytes()).hexdigest()
            assert prev[str(p.relative_to(ROOT.parents[1]))]==v
            print(v,' ../'+str(p.relative_to(ROOT.parent)),file=f)
