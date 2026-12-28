"""Prespecified endpoints plus descriptive coverage, control utilities and grouping diagnostics."""
import sys
from pathlib import Path
import numpy as np
from cohort import ROOT,ROWS,PREV,path,prior,digest,read,BUILD,SWITCH
from run31 import MODES,A,B,C,D,E
from score29 import write,summarize


def evaluate(i,detail):
    row=ROWS[i]
    meta,data=read(path(row))
    assert meta['parent_sha256']==digest(prior(PREV[i])) and all(meta[k]==v for k,v in row.items())
    d={k[5:]:v for k,v in data.items() if k.startswith('exam_')}
    m=np.array(list(MODES))[d['mode']]
    b=d['build'].astype(bool)
    take=d['switch'].astype(bool)
    assert np.array_equal(take,b&(d['select']>=.5))
    target=d['truth'][:,D:]
    def acc(a): return (a==target).mean(1)
    old=acc(d['old'][:,D:])
    alt=acc(d['alternative'])
    live=acc(d['executed'])
    assert np.array_equal(live,np.where(take,alt,old))
    j=np.arange(len(b))[:,None]
    labels=d['group'][:,D:]
    change=d['rates'][j,labels]<.5
    hidden=d['condition'][:,D:]
    group_acc=(change==hidden).mean(1)
    counts=np.array([np.bincount(g,minlength=4) for g in labels])
    observed=d['initial'][:,A:B]
    base_loss,group_loss=d['loss'].T
    assert np.allclose(group_loss,((d['rates'][j,d['group'][:,A:B]]-observed)**2).mean(1))
    sel=d['select']>=.5
    rev=b&(d['swapped']>=.5)
    prior_q=d['previous_mse']
    actual_q=np.where(take,d['new_mse'],prior_q)
    def utility(build,sw):
        return .1+.8*np.where(sw,alt,old)-BUILD*build-SWITCH*sw
    stay=utility(False,False)
    pay=utility(b,take)
    legacy=d['legacy']>=.5
    masked=d['masked']>=.5
    wanted=m!='X'
    metrics=dict(build=b.astype(int),switch=take.astype(int),action_loss=base_loss,class_loss=group_loss,
                 brier_gain=base_loss-group_loss,class_accuracy=group_acc,used=(counts>0).sum(1),
                 major=counts.max(1)/(E-D),old=old,proposed=alt,actual=live,advantage=live-old,
                 mse_before=prior_q,mse_after=actual_q,drop=prior_q-actual_q,
                 trial_old=d['compare'][:,0],trial_new=d['compare'][:,1],observed=d['feedback'].mean(1),
                 utility=pay,stay=stay,utility_gain=pay-stay,force=utility(True,sel),
                 force_gain=pay-utility(True,sel),legacy=utility(legacy,legacy&sel),
                 legacy_build=legacy.astype(int),legacy_actual=np.where(legacy&sel,alt,old),
                 masked_build=masked.astype(int),mask_loss=(b==wanted).astype(int)-(masked==wanted).astype(int),
                 swap_loss=live-np.where(rev,alt,old))
    for k in ('pooled','shuffled','broken','direct'):
        metrics[k]=acc(d[k+'_action'])
        metrics[k+'_gain']=alt-metrics[k]
    info=dict(row)
    for k in MODES:
        ids=m==k
        assert ids.sum()==10
        info.update({k+'_'+key:v[ids].mean() for key,v in metrics.items()})
    for k in ('utility','stay','utility_gain','force','force_gain','legacy','actual','legacy_actual','direct'):
        info['all_'+k]=metrics[k].mean()
    for k in ('pooled','shuffled','broken','direct'):
        info['LP_'+k+'_gain']=metrics[k+'_gain'][np.isin(m,['L','P'])].mean()
    info['LPX_mask']=metrics['mask_loss'][np.isin(m,['L','P','X'])].mean()
    info['LT_swap']=metrics['swap_loss'][np.isin(m,['L','T'])].mean()
    info['build_pass']=int(all(info[k+'_build']>=.8 for k in 'LPT') and
                           all(info[k+'_build']<=.2 for k in 'XS'))
    info['choice_pass']=int(all(info[k+'_switch']>=.8 for k in 'LP') and
                            all(info[k+'_switch']<=.1 for k in 'XST'))
    info['class_pass']=int(all(info[k+'_brier_gain']>=.05 and info[k+'_class_accuracy']>=cut
                               for k,cut in [('L',.85),('P',.75)]))
    info['model_pass']=int(all(info[k+'_actual']>=cut and info[k+'_advantage']>=.2 and info[k+'_drop']>=.04
                               for k,cut in [('L',.85),('P',.75)]) and min(info['T_actual'],info['S_actual'])>=.98)
    info['ablation_pass']=int(all(info['LP_'+k+'_gain']>=.2 for k in ('pooled','shuffled','broken'))
                              and info['LPX_mask']>=.15 and info['LT_swap']>=.2)
    info['utility_pass']=int(info['all_utility_gain']>=.04)
    info['pass']=int(all(v for k,v in info.items() if k.endswith('_pass')))
    for j,k in enumerate(m):
        case={name:v[j] for name,v in metrics.items()}
        if k not in 'LPX': case['mask_loss']=''
        detail.append(dict(**row,mode=str(k),rep=d['rep'][j],request=d['request'][j],select=d['select'][j],
                           **case))
    # A correct "build" label is specified only for L,P,X in the masking test.
    del info['S_mask_loss'],info['T_mask_loss']
    return info


if __name__=='__main__':
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
    detail=[]
    rows=[evaluate(i,detail) for i in range(len(ROWS))]
    summarize(rows,dest)
    write(dest/'episodes.csv',detail)
    for r in rows:
        print(r['seed'],*[r[k] for k in r if k.endswith('pass')],
              *[f"{r[k]:.6f}" for k in ('L_actual','P_actual','P_class_accuracy','LPX_mask','LT_swap','all_utility_gain')])
