"""Cross-check headline numbers from the individual records, excluding pilots."""
from pathlib import Path
import csv,json
def table(path):return list(csv.DictReader(Path(path).open()))
def fmt(x,n=2):return ('%.*f'%(n,x)).replace('.',',')
text=Path('decision.md').read_text()
def mean(rows,k):
    assert len(rows)==16
    return sum(float(row[k]) for row in rows)/16
for base,expected in [('.',0),('contrast',0),('practice',0),('both',0),('control-both',0),('value-both',3)]:
    folder=Path(base)/'results/main'
    decisions=table(folder/'criteria.csv')
    assert len(decisions)==16 and sum(int(row['joint']) for row in decisions)==expected
    summary=json.loads((folder/'decision.json').read_text())
    assert summary['counts']['joint']==expected and not summary['primary_pass']
    rows=table(folder/'conditions.csv')
    assert len(rows)==112
    def m(c,k):return mean([r for r in rows if r['case']==c],k)
    for k in ('4','6'):
        new=m('bad'+k,'worked')
        if new:assert fmt(100*new)+'%' in text or fmt(100*new)+' /' in text or fmt(100*new)+' |' in text
    print(base,len(rows),'stand groups, passes',expected)
late=table('results/comparison/main/late-measurement.csv')
assert sum(int(r['joint']) for r in table('results/comparison/main/unpriced.csv'))==0
for k,ok,n in [('4',2026,3714),('6',2029,3801)]:
    key='bad'+k
    assert 4096*m(key,'worked')==n
    assert 4096*m('ok'+k,'probe')==ok
    assert m(key,'probe')==1
    assert fmt(100*m(key,'exact'))+'%' in text
    for a in ('old_mse','mse','short_mse','random_mse','regression_mse','reversed_mse','capped_mse','no_mse'):
        assert fmt(m(key,a),4) in text,(k,a,fmt(m(key,a),4))
    pair=[x for x in late if x['model']=='value-both' and x['case']==key]
    assert mean(pair,'corrupt_worked')==0
    assert fmt(mean(pair,'corrupt_mse'),4) in text
    print(key,n,'worked of 4096, unnecessary probes',ok,'of 4096, no success with common contamination')
print('Summary checks passed')
