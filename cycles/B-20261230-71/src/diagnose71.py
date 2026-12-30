"""Post hoc. Discrimination and calibration at the untouched first decision."""
import pandas as pd
from scipy.stats import rankdata
from train71 import np,STORE,HOLD,RUNS,LAWS,read,sub,SIZE
from decide71 import SCENES,M
from score71 import OUT,STALLED


def auc(pos,neg):
    n = len(pos)
    return (rankdata(np.r_[pos,neg])[:n].sum()-n*(n+1)/2)/(n*len(neg))


def diagnose():
    lines = pd.read_csv(OUT/'lines.csv')
    rows = []
    for law in LAWS:
        data = [read(STORE/f'choices_{line}_{law}.zip')[1] for line in HOLD]
        for k in RUNS:
            dk = [sub(d,str(k)) for d in data]
            for x in (0,1):
                w = lines[(lines.law==law)&(lines.run==k)&(lines.token==x)]
                v = w.groupby(['scene','policy']).net.sum()/(len(HOLD)*M)
                on,off = [np.concatenate([d['hints'][:,0,i] for d in dk]) for i in (0,1)]
                yes,no = [SIZE*np.concatenate([d['values'][list(SCENES).index(s),x,:,0,0]
                           for d in dk]).astype(float) for s in ('early','none')]
                rows.append(dict(run=k,cohort='stalled' if k in STALLED else 'active',
                    law=law,token=x,hint_auc=auc(on,off),value_auc=auc(yes,no),
                    early_pred=yes.mean(),early_real=v['early','first']-v['early','never'],
                    none_pred=no.mean(),none_real=v['none','first']-v['none','never'],
                    fp_rate=(no>0).mean(),fp_pred=no[no>0].mean() if (no>0).any() else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'initial.csv',index=False)
    print(df.groupby('cohort').mean(numeric_only=True).round(5).to_string())
    part = df[df.cohort=='stalled']
    print('Stalled, mean forecast among initial false starts:',
          (part.fp_pred*part.fp_rate).sum()/part.fp_rate.sum())
    mix = lines[(lines.run.isin(STALLED))&lines.scene.isin(['early','late','none'])]
    p = mix.groupby(['run','law','line','policy']).net.mean().unstack()/(128*M)
    p['vs_first'] = p.agent-p['first']
    p['vs_fifth'] = p.agent-p.fifth
    p.to_csv(OUT/'paired.csv')
    print((p[['vs_first','vs_fifth']]>0).sum())


if __name__=='__main__':
    diagnose()
