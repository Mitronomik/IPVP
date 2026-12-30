"""Descriptive comparisons after scoring. No new fits or tuning."""
import pandas as pd
from train73 import np,ROOT,STORE,read,sub,HOLD,RUNS,LAWS
from layout73 import CASES
from score73 import STALLED,PRIMARY,OUT


def analyze():
    for name in ('lines','runs','pooled','criteria','paired'):
        def main(path):
            q = pd.read_csv(path/(name+'.csv'))
            sel = q.horizon==8
            if 'scene' in q:
                sel &= q.scene.isin(PRIMARY)
            return q[sel].reset_index(drop=True)
        a,b = main(OUT),main(ROOT/'audit'/'superseded')
        pd.testing.assert_frame_equal(a,b,check_exact=True)
        print(name,len(a),'primary rows unchanged')
    fits = []
    for k in RUNS:
        _,w = read(STORE/f'fit_{k}.zip')
        for tag in ('agent','raw','shuffle'):
            s = sub(w,tag)
            j = s['totals'].argmax()
            fits.append(dict(run=k,policy=tag,cut=s['cut'][0],total=s['totals'][j],
              purchases=s['counts'][j],loss=s['loss'][-1] if 'loss' in s else np.nan))
    df = pd.DataFrame(fits)
    df.to_csv(OUT/'calibration.csv',index=False)
    print(df.to_string(index=False))
    rows = []
    for line in HOLD:
        for law in LAWS:
            _,out = read(STORE/f'choices_{line}_{law}.zip')
            for k in STALLED:
                d = sub(out,str(k))
                for p in ('agent','old','cut','shuffle','raw','never','forced'):
                    n,f = [CASES.index((8,s,p)) for s in ('none','final')]
                    saved = d['when'][n]<0
                    used = (d['when'][f]==7)&(d['seen'][f,...,7]>=0)
                    same = np.ones_like(saved)
                    for i,s in [(n,'none'),(f,'final')]:
                        same &= d['when'][i]==d['when'][CASES.index((8,s,'agent'))]
                    rows.append(dict(policy=p,pairs=saved.size,both=(saved&used).sum(),
                        save_only=(saved&~used).sum(),use_only=(~saved&used).sum(),
                        neither=(~saved&~used).sum(),same_timing=same.sum()))
    pairs = pd.DataFrame(rows).groupby('policy').sum()
    pairs.to_csv(OUT/'joint.csv')
    print(pairs.to_string())
    lines = pd.read_csv(OUT/'paired.csv')
    lines = lines[lines.run.isin(STALLED)&(lines.horizon==8)&lines.scene.isin(['none','final'])]
    g = lines.groupby(['run','law','line'])[['vs_old','vs_raw','vs_shuffle']].mean()
    g.to_csv(OUT/'differences.csv')
    print('Wins on equally weighted none and final, out of',len(g))
    print((g>0).sum())
    print('Mean paired advantage in episode points')
    print(g.mean())


if __name__=='__main__':
    analyze()
