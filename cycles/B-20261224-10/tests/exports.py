"""Audit the image column against per-task results. Verify the decision did not change."""
import csv
from pathlib import Path
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
for group in ('pilot','main'):
    old=Path('audit/first_export');new=Path('results')
    assert (old/f'{group}-decision.json').read_bytes()==(new/f'{group}-decision.json').read_bytes()
    behavior=read(new/f'{group}-behavior.csv')
    for suffix in ('','-summary'):
        name=f'{group}-criteria{suffix}.csv'
        x=read(old/name);y=read(new/name)
        assert len(x)==len(y)
        for a,b in zip(x,y):
            if suffix:
                if a['metric']!='max_false_image_switch':assert a==b
            else:
                g=a['seed']
                for k,v in a.items():
                    if v!=b[k]:
                        print(group,g,k,v,'corrected to',b[k])
                        assert k=='max_false_image_switch'
                def measure(tasks,risk):
                    rows=[float(r['change']) for r in behavior if r['seed']==g and r['task'] in tasks and
                          r['history'] in ('H','M') and ((r['history']=='H')==(r['level']=='high'))==risk]
                    assert len(rows)==len(tasks)*2
                    return (min if risk else max)(rows)
                for prefix,tasks in [('',('old','opposite')),('image_',('images',))]:
                    assert measure(tasks,False)==float(b['max_false_'+prefix+'switch'])
                    assert measure(tasks,True)==float(b['min_'+prefix+'switch'])
    print(group,'all decision fields unchanged, conflict columns verified')
