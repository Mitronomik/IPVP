from history42 import ROOT,N,read,COHORT,np,LENGTHS
import pandas as pd
from scipy.stats import t as student

def score(row):
    h,d=read(ROOT/('artifacts/history_'+row['seed']+'.zip'))
    assert h['row']==row and h['order']==LENGTHS+['exact','product48']
    ids=dict(group='pilot' if row['group']=='pilot' else row['origin'],seed=row['seed'])
    for k in ['ind','absent']:
        v=d[k+'_counts']
        assert np.all(v.sum(-1)==np.array(LENGTHS)[:,None,None])
        assert v.min()>=0 and np.diff(v,axis=0).min()>=0
        assert np.array_equal(v[:,:,:,2:].sum(-1),d['past_true'].cumsum(0))
        act=d[k+'_action']
        assert np.array_equal(act,d[k+'_values'].argmax(-1))
        assert np.allclose(d[k+'_prior'][act==0],d[k+'_after'][act==0])
    rows=[]
    for i,stage in enumerate(h['order']):
        buy=d['absent_action'][i]>0
        correct=d['ind_action'][i]==d['slot']+1
        rows.append(dict(**ids,stage=stage,unneeded=buy.mean(),unneeded_n=buy.sum(),
                         independent=correct.mean(),independent_n=correct.sum(),
                         echo=((d['ind_action'][i]>0)&~correct).mean(),
                         prior_null=d['absent_prior'][i].mean(),prior_ind=d['ind_prior'][i].mean(),
                         acc_null=((d['absent_after'][i]>=.5)==d['truth']).mean(),
                         acc_ind=((d['ind_after'][i]>=.5)==d['truth']).mean()))
    drop=rows[1]['unneeded']-rows[3]['unneeded']
    verdict=dict(**ids,drop=drop,product_drop=rows[1]['unneeded']-rows[5]['unneeded'],
                 decrease=int(drop>=.15),low=int(rows[3]['unneeded']<=.15),
                 useful=int(rows[3]['independent']>=.90),exact_low=int(rows[4]['unneeded']<=.15))
    verdict['passed']=verdict['decrease']*verdict['low']*verdict['useful']
    return rows,verdict

if __name__=='__main__':
    rows,decisions=zip(*(score(row) for row in COHORT))
    df=pd.DataFrame(sum(rows,[]))
    verdict=pd.DataFrame(decisions)
    df.to_csv(ROOT/'results/history.csv',index=False,float_format='%.10f')
    verdict.to_csv(ROOT/'results/criteriaA.csv',index=False,float_format='%.10f')
    print(df[df.group=='16'].drop(columns=['group','seed']).groupby('stage',sort=False).mean().round(5).to_string())
    print(verdict.groupby('group')[['decrease','low','useful','exact_low','passed']].sum())
    for col in ['drop','product_drop']:
        x=verdict[verdict.group=='16'][col]
        w=x.sem()*student.ppf(.975,len(x)-1)
        print(col,x.mean(),x.mean()-w,x.mean()+w)
