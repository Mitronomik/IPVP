"""Descriptive timing, failure modes and cost of blindly restoring both components."""
from train78 import np,OUT,PANELS,STORE,read,potential,rates,observe,N,T,L
from decide78 import SCENES,EARLY
import pandas as pd

def analyze():
    d = pd.read_csv(OUT/'summary.csv')
    timing = pd.read_csv(OUT/'timing.csv')
    speed,blind = [],[]
    for (panel,sc,tag),g in timing.groupby(['panel','scene','tag']):
        x = g.sort_values('step').correct.to_numpy()[36:]
        b = np.where((x[:-2]>=.6)&(x[1:-1]>=.6)&(x[2:]>=.6))[0]
        speed.append(dict(panel=panel,scene=sc,tag=tag,first8=x[:8].mean(),last8=x[-8:].mean(),
                          start60=1+int(b[0]) if len(b) else None))
    pd.DataFrame(speed).to_csv(OUT/'speed.csv',index=False)
    for panel in PANELS:
        u = read(STORE/f'{panel}_tape.zip')[1]['u'][:,36:].repeat(4,axis=2)
        for j,sc in enumerate(SCENES):
            key = EARLY^j
            env = potential(*rates(key<2,key%2),u)
            meta,r = read(STORE/f'{panel}_{sc}.zip')
            def cost(choice):
                return observe(*env,np.broadcast_to(choice,(28,N)))[1].sum(-1).mean()
            a = r['a'][:8,56:]
            h = a==key
            correct_s,correct_p = a//2==key//2,a%2==key%2
            eq = np.testing.assert_allclose
            loss = r['loss'][:8,36:].sum(-1).mean()
            eq(cost(key),r['loss'][-1,36:].sum(-1).mean())
            blind.append(dict(panel=panel,scene=sc,correct=h.mean(),
                wrong_source_only=(~correct_s&correct_p).mean(),wrong_price_only=(correct_s&~correct_p).mean(),
                both_wrong=(~correct_s&~correct_p).mean(),net=loss,always_original=cost(EARLY),
                always_middle=cost(EARLY^3),oracle=cost(key)))
    b = pd.DataFrame(blind)
    b.to_csv(OUT/'errors.csv',index=False)
    print(b.round(5).to_string(index=False))
    z = d[d.scene.isin(['source','price'])&(d.window=='post')]
    mixture = z.groupby(['panel','tag'])[['correct','loss']].mean()
    mixture.to_csv(OUT/'mixture.csv')
    print(mixture.round(5))
    print(d[(d.tag=='net')&d.window.isin(['first','end'])].round(5).to_string(index=False))
    print(pd.DataFrame(speed).query("tag=='net'").round(5).to_string(index=False))
    c = pd.read_csv(OUT/'criteria.csv')
    gates = ['basics','accuracy','components','direct','leakage','pair','improvement','behavior',
             'use','inhibit','specific','memory','passed']
    totals = c.groupby('panel')[gates].sum()
    totals.loc['same_runs'] = c.groupby('run')[gates].all().sum()
    totals.to_csv(OUT/'gates.csv')
    print(totals.to_string())
    print(c.groupby('panel')[['n','success']].sum())


if __name__=='__main__':
    analyze()
