"""Frozen B32 criteria, aggregated by parent before intervals."""
import sys
import numpy as np
from pathlib import Path
from family import ROOT,ROWS,PREV,path,source,digest,read
from method import COST
from run32 import MODES
from score29 import write,summarize


def evaluate(i,detail):
    row=ROWS[i]
    meta,data=read(path(row))
    assert meta['parent_sha256']==digest(source(PREV[i])) and all(meta[k]==v for k,v in row.items())
    d={k[5:]:v for k,v in data.items() if k.startswith('exam_')}
    m=np.array(list(MODES))[d['mode']]
    search=d['search'].astype(bool)
    adopt=d['adopt'].astype(bool)
    masked=d['masked']>=.5
    raw=d['actual']
    net=raw-COST*search
    assert np.array_equal(search,d['request']>=.5)
    assert np.array_equal(adopt,np.where(search,d['designed_accept'],d['habit_accept'])>=.5)
    assert np.array_equal(raw,np.where(search,d['force'],d['skip']))
    a=d['alignment']
    metrics=dict(search=d['search'],adopt=d['adopt'],mask=masked.astype(int),initial=d['evidence'][:,0],
                 classes=d['evidence'][:,1],habit_gain=d['habit_loss'][:,0]-d['habit_loss'][:,1],
                 design_gain=d['designed_loss'][:,0]-d['designed_loss'][:,1],
                 alignment=a,random_alignment=d['random_alignment'],shuf_alignment=d['shuf_alignment'],
                 over_random=a-d['random_alignment'],over_shuffled=a-d['shuf_alignment'],
                 novel=(search&(d['nearest']<.995)).astype(int),nearest=d['nearest'],
                 actual=raw,observed=d['feedback'].mean(1),baseline=d['baseline'],improve=raw-d['baseline'],
                 utility=net,skip=d['skip'],force=d['force']-COST,net_gain=net-d['skip'],
                 pooled=d['pooled_mse'],error=d['effective_mse'],
                 test_prior=np.where(search,d['designed_compare'][:,0],d['habit_compare'][:,0]),
                 test_candidate=np.where(search,d['designed_compare'][:,1],d['habit_compare'][:,1]))
    for k in ('habit','designed','permuted','random','direct','full'):
        metrics[k]=d[k+'_value']
        metrics[k+'_mse']=d[k+'_mse']
        if k!='designed': metrics['gain_'+k]=d['designed_value']-d[k+'_value']
    r=dict(row)
    for k in MODES:
        ids=m==k
        assert ids.sum()==8
        r.update({k+'_'+key:v[ids].mean() for key,v in metrics.items()})
        r[k+'_reduction']=1-r[k+'_error']/r[k+'_pooled']
    for k in ('over_random','over_shuffled','novel','gain_random','gain_permuted','gain_direct','gain_full',
              'actual','designed','random','permuted','direct','full','nearest'):
        r['LP_'+k]=metrics[k][np.isin(m,['L','P'])].mean()
    for k in ('utility','actual','observed','skip','net_gain','force','baseline','full','direct'):
        r['all_'+k]=metrics[k].mean()
    r['LI_accuracy']=(r['L_search']+1-r['I_search'])/2
    r['LI_masked']=(r['L_mask']+1-r['I_mask'])/2
    r['LI_loss']=r['LI_accuracy']-r['LI_masked']
    r['diagnose_pass']=int(min(r['L_search'],r['P_search'])>=.75 and max(r['I_search'],r['S_search'])<=.25
                           and r['LI_loss']>=.25)
    r['synthesis_pass']=int(min(r['L_alignment'],r['P_alignment'])>=.75 and r['LP_novel']>=.75
                            and min(r['LP_over_random'],r['LP_over_shuffled'])>=.3)
    r['update_pass']=int(all(r[k+'_adopt']>=.75 and r[k+'_actual']>=.78 and r[k+'_improve']>=.2
                             and r[k+'_reduction']>=.4 for k in 'LP'))
    r['preserve_pass']=int(r['I_actual']>=.8 and r['S_actual']>=.87 and r['X_adopt']<=.25)
    r['controls_pass']=int(min(r['LP_gain_random'],r['LP_gain_permuted'])>=.08 and r['all_net_gain']>=.06)
    r['pass']=int(all(v for k,v in r.items() if k.endswith('_pass')))
    for j,k in enumerate(m):
        detail.append(dict(**row,mode=str(k),rep=d['rep'][j],p=d['request'][j],**{key:v[j] for key,v in metrics.items()}))
    return r


if __name__=='__main__':
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
    detail=[]
    rows=[evaluate(i,detail) for i in range(len(ROWS))]
    summarize(rows,dest)
    write(dest/'episodes.csv',detail)
    for r in rows:
        print(r['seed'],*[r[k] for k in r if k.endswith('pass')],
              *[f"{r[k]:.5f}" for k in ('L_actual','P_actual','X_adopt','LI_loss','all_net_gain')])
