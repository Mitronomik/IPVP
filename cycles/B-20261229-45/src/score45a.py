"""Use the B45 scorer on the registered primary subset."""
import hashlib
import pandas as pd
from scipy.stats import t
from run45a import PANEL, MODES, read, ROOT, STEPS, BATCH
from score45 import analyze, metrics, gates, OUT

hist = []
for mode in MODES:
    for row in PANEL:
        seed = int(row['seed'])
        h, d = read(ROOT/f'artifacts/{mode}_{seed}.zip')
        assert h['row']==row and h['mode']==mode
        base = ROOT/f'artifacts/origin_{seed}.zip'
        assert h['base_sha256']==hashlib.sha256(base.read_bytes()).hexdigest()
        for phase in ['check','value']:
            counts = d[phase+'_hist']
            assert counts.sum()==STEPS*BATCH
            assert (counts[22:27].sum()==0)==(mode=='gap')
            hist.append(dict(mode=mode,seed=seed,phase=phase,**{f'j{i}':v for i,v in enumerate(counts)}))
        analyze(row,d)
        for record in [gates[-1],metrics[-1]]:
            record['mode'] = mode

g = pd.DataFrame(gates)
x = pd.DataFrame(metrics)
assert len(g)==len(x)==26
summary = []
for mode, part in x.groupby('mode'):
    for k in part.columns.difference(['panel','seed','mode']):
        y = part[k].astype(float)
        rad = t.ppf(.975,len(y)-1)*y.sem()
        summary.append(dict(mode=mode,metric=k,mean=y.mean(),lo=y.mean()-rad,hi=y.mean()+rad))
for name, table in [('criteria',g),('outcomes',x),('training',pd.DataFrame(hist)),
                    ('intervals',pd.DataFrame(summary))]:
    table.to_csv(OUT/(name+'45a.csv'),index=False,float_format='%.10g')
print(g.drop(columns=['seed','panel']).groupby('mode').sum().T)
print(x.groupby('mode')[['cheap_ask','cheap_I_buy','cheap_D_buy','cheap','cheap_vs_no',
                         'cheap_vs_swap','mix_free_vs_mix_always']].mean().T)
