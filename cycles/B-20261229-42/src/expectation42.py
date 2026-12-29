"""Secondary audit after scoring. Integrate over the latent outcome and both signal values."""
import pandas as pd
from run42 import ROOT,COHORT,read,REGIMES,COSTS,np

def rescore(row):
    h,d=read(ROOT/('artifacts/confirm_'+row['seed']+'.zip'))
    ok=d['first']>=0
    slot=d['slot'][ok]
    invert=d['invert'][ok]
    ix=np.arange(len(slot))
    for k,(r,none) in enumerate(REGIMES):
        for j,c in enumerate(COSTS):
            action=d['action'][k,j]
            prob=0.
            for truth,weight in [(1,r),(0,1-r)]:
                useful=(action==1+slot)&(not none)
                plus=np.where(useful,.86 if truth else .14,r*.86+(1-r)*.14)
                plus=np.where(invert,1-plus,plus)
                acc=0.
                for bit,p in [(0,1-plus),(1,plus)]:
                    choice=np.where(action==0,d['prior'][k],d['cf'][k][action-1,bit,ix])>=.5
                    acc+=p*(choice==truth)
                prob+=weight*acc
            optimum=r if none else max(r,.86-c)
            value=prob-c*(action!=0)
            assert np.all(value<=optimum+1e-12)
            yield dict(group='pilot' if row['group']=='pilot' else row['origin'],
                       seed=row['seed'],regime=k,price=c,expected=value.mean(),
                       optimum=optimum,regret=optimum-value.mean())

if __name__=='__main__':
    df=pd.DataFrame([record for row in COHORT for record in rescore(row)])
    df.to_csv(ROOT/'results/expectation.csv',index=False,float_format='%.10f')
    print(df[df.regime<3].groupby('group')[['expected','optimum','regret']].mean())
    print(df[df.group=='16'].groupby(['regime','price'])[['expected','optimum','regret']].mean())
