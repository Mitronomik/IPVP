"""Transfer by mixture weights and timing of direct and closed-loop costs."""
import pandas as pd
from train79 import np,OUT,PANELS,STORE,read,sha
from decide79 import SCENES,CF,NAMES


def analyze():
    d = pd.read_csv(OUT/'summary.csv')
    rows = []
    for panel in PANELS:
        base = d[(d.panel==panel)&(d.window=='post')]
        for p,q in [(.2,.2),(.2,.8),(.8,.2),(.8,.8),(.5,.5),(.75,.75)]:
            weights = dict(full=p*q,source=p*(1-q),price=(1-p)*q,none=(1-p)*(1-q))
            for tag,g in base.groupby('tag'):
                w = g.scene.map(weights)
                assert abs(w.sum()-1)<1e-10
                rows.append(dict(panel=panel,return_source=p,return_price=q,tag=tag,
                     loss=(g.loss*w).sum(),correct=(g.correct*w).sum()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'transfer.csv',index=False)
    print(df.pivot(index=['panel','return_source','return_price'],columns='tag',values='loss')
          [['net','common','zero','constant','old78','rule']].round(5).to_string())
    part = d[d.scene.isin(['source','price'])&(d.window=='post')]
    mixture = part.groupby(['panel','tag'])[['correct','loss']].mean()
    mixture.to_csv(OUT/'mixture.csv')
    print(mixture.round(6))
    rows = []
    for panel in PANELS:
        for scene in ('source','price'):
            name = panel+'_'+scene
            a = read(STORE/f'{name}.zip')[1]['a']
            log = read(STORE/f'{name}_weights.zip')[1]
            j = int(scene=='price')
            for label,l,r in [('first',36,44),('next',44,52),('last',52,64),('post',36,64)]:
                def accuracy(tag):
                    aa = a[[NAMES.index(f'{tag}_{k}') for k in range(8)],l:r]
                    truth = a[-1,l:r]
                    return [(aa//2==truth//2).mean(),(aa%2==truth%2).mean()]
                net = accuracy('net')
                g = log['g'][:,l:r].mean((0,1,2))/65535
                def cut(i):
                    return accuracy(('drop_s','drop_p')[i])[i]
                rows.append(dict(panel=panel,scene=scene,window=label,
                    valid_weight=g[j],stale_weight=g[1-j],
                    gain=net[j]-cut(j),harm=cut(1-j)-net[1-j],
                    valid_accuracy=net[j],stale_dimension_accuracy=net[1-j]))
    effects = pd.DataFrame(rows)
    effects.to_csv(OUT/'effects.csv',index=False)
    print(effects.round(5).to_string(index=False))
    primary = pd.read_csv(OUT/'criteria.csv')
    tied = pd.read_csv(OUT/'ties_criteria.csv')
    print('Gate changes under near-tie sensitivity')
    print((primary.iloc[:,2:11]!=tied.iloc[:,2:11]).sum().to_string())
    print('Max absolute changes in accuracy components and benefit/harm')
    cols = ['source_end','price_end','source_gain','source_harm','price_gain','price_harm']
    print((primary[cols]-tied[cols]).abs().max())


if __name__=='__main__':
    analyze()
