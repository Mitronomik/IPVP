"""Audit identical pre-request information and score rearrangement costs."""
from spread44 import ROOT,read,COHORT,N,M,LAYOUTS,np
import pandas as pd
from scipy.stats import t as student

def score(row):
    seed=row['seed']
    ids=dict(group='pilot' if row['group']=='pilot' else row['origin'],seed=seed)
    meta,d=read(ROOT/f'artifacts/spread_{seed}.zip')
    assert meta['m']==M and meta['row']==row and meta['layouts']==LAYOUTS
    assert (d['groups'].sum(2)==144).all() and (d['shuffled'].sum(1)==144).all()
    assert np.all(d['actions'][:,1:,:,:5]==d['actions'][0,1:,:,:5])
    assert np.array_equal(d['actions'][0,0],d['actions'][0,2])
    rows=[]
    for i,m in enumerate(M):
        assert np.all(d['groups'][i]%(192//m)==0)
        p=d['p'][i]
        for j,layout in enumerate(LAYOUTS):
            log=d['actions'][i,j]
            ask=log[:,4]>0
            use=log[:,7]==1
            new=log[:,4]==d['slot']+1
            assert np.array_equal(log[:,5],np.where(ask,np.where(new,d['fresh'][i],d['replay'][i]),-1))
            price=.008*ask
            expected=np.where(use,p,.75)-price
            stop=np.where(log[:,0]>=.75,p,.75)
            measured=np.where(use,d['final'][i]/64,.75)-price
            rows.append(dict(**ids,m=m,layout=layout,ask=ask.mean(),fresh=new.mean(),
                risk=log[:,1].mean(dtype=float),target=((.75-p)**2).mean(),
                expected=expected.mean(),observed=measured.mean(),gain=(expected-stop).mean(),
                mse=((log[:,6]-p)**2).mean()))
    original=rows[::3]
    low=[original[1],original[2]]
    high=[original[4],original[5]]
    avg=lambda part,key:np.mean([r[key] for r in part])
    freq=avg(low,'fresh')
    gap=freq-avg(high,'fresh')
    risk=avg(low,'risk')-avg(high,'risk')
    gain=avg(low,'gain')
    verdict=dict(**ids,low=freq,high=avg(high,'fresh'),gap=gap,risk_gap=risk,gain=gain,
        mixing_loss=rows[0]['expected']-rows[1]['expected'],
        sorting_loss=rows[-3]['expected']-rows[-1]['expected'],
        requests=int(freq>=.60),contrast=int(gap>=.25),risk=int(risk>0),benefit=int(gain>0),
        passed=int(freq>=.60 and gap>=.25 and risk>0 and gain>0))
    return rows,verdict

if __name__=='__main__':
    records,checks=zip(*map(score,COHORT))
    df=pd.DataFrame(sum(records,[]))
    verdict=pd.DataFrame(checks)
    df.to_csv(ROOT/'results/spread.csv',index=False,float_format='%.10f')
    verdict.to_csv(ROOT/'results/criteriaA.csv',index=False,float_format='%.10f')
    print(verdict.groupby('group')[['requests','contrast','risk','benefit','passed']].sum())
    sub=df[df.group=='16'].drop(columns=['group','seed'])
    print(sub.groupby(['m','layout'],sort=False).mean().round(6).to_string())
    for col in ['low','high','gap','risk_gap','gain','mixing_loss','sorting_loss']:
        x=verdict[verdict.group=='16'][col]
        w=x.sem()*student.ppf(.975,len(x)-1)
        print(col,x.mean(),x.mean()-w,x.mean()+w)
