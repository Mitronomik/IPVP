"""Fixed B30 endpoints. All means first within parent, no pooling of episodes as systems."""
import sys
import numpy as np
from pathlib import Path
from lineage import ROOT,ROWS,path,source,digest,read
from agent import BUILD,SWITCH
from run30 import MODES,REPS
from score29 import write,summarize


def evaluate(r,detail):
    meta,data=read(path(r))
    assert meta['parent_sha256']==digest(source(r)) and all(meta[k]==v for k,v in r.items())
    d={k[5:]:v for k,v in data.items() if k.startswith('exam_')}
    b=d['build'].astype(bool)
    s=d['switched'].astype(bool)
    assert np.array_equal(s,b&(d['select']>=.5))
    assert np.array_equal(d['executed'],np.where(s[:,None],d['new_action'],d['old_action']))
    mode=np.array(list(MODES))[d['mode']]
    def accuracy(a):
        return (a==d['target']).mean(1)
    old,new,shuf,refit=[accuracy(d[k+'_action']) for k in ('old','new','shuf','refit')]
    policy=accuracy(d['executed'])
    swap=b&(d['swapped']>=.5)
    forced=d['select']>=.5
    def util(acc,built,taken):
        # Expected one-bit payout conditional on correctness, net of explicitly priced operations.
        return .1+.8*acc-BUILD*built-SWITCH*taken
    u=util(policy,b,s)
    stay=util(old,0,0)
    replace=util(new,1,1)
    compare=util(np.where(forced,new,old),1,forced)
    masked=d['masked']>=.5
    masked_u=util(np.where(masked&forced,new,old),masked,masked&forced)
    mse=np.where(s,d['new_mse'],d['old_mse'])
    metrics=dict(build=b.astype(int),switch=s.astype(int),without_outcomes=masked.astype(int),
                 compare_only=forced.astype(int),swapped_switch=swap.astype(int),initial=d['notice'][:,0],
                 trial_old=d['compare'][:,0],trial_new=d['compare'][:,1],width=d['width'],
                 old=old,new=new,policy=policy,shuffled=shuf,refit=refit,
                 gain=policy-old,gain_shuf=new-shuf,gain_refit=new-refit,
                 swapped=np.where(swap,new,old),gain_swap=policy-np.where(swap,new,old),
                 old_mse=d['old_mse'],new_mse=d['new_mse'],refit_mse=d['refit_mse'],
                 mse=mse,drop=d['old_mse']-mse,observed=d['feedback'].mean(1),
                 utility=u,stay=stay,replace=replace,compare=compare,masked=masked_u,
                 gain_stay=u-stay,gain_replace=u-replace,gain_compare=u-compare,gain_masked=u-masked_u)
    far=(d['far_executed']==d['far_target']).mean(1)
    far_old=(d['far_old']==d['far_target']).mean(1)
    far_new=(d['far_new']==d['far_target']).mean(1)
    for i,k in enumerate(mode):
        detail.append(dict(**r,mode=str(k),rep=d['rep'][i],request_p=d['request'][i],select_p=d['select'][i],
                           **{name:v[i] for name,v in metrics.items()},
                           far=far[i] if k=='D' else '',far_old=far_old[i] if k=='D' else '',
                           far_new=far_new[i] if k=='D' else ''))
    result=dict(r)
    for k in MODES:
        ids=mode==k
        assert ids.sum()==REPS
        result.update({k+'_'+key:v[ids].mean() for key,v in metrics.items()})
    for k,v in metrics.items():
        result['all_'+k]=v.mean()
    result.update(far=far[mode=='D'].mean(),far_old=far_old[mode=='D'].mean(),far_new=far_new[mode=='D'].mean(),
                  signal=metrics['gain_shuf'][np.isin(mode,['D','R'])].mean(),
                  trial_effect=metrics['gain_swap'][np.isin(mode,['R','T'])].mean())
    result['notice_pass']=int(all(result[k+'_build']>=9/12 for k in 'DRT') and result['S_build']<=2/12)
    result['switch_pass']=int(all(result[k+'_switch']>=9/12 for k in 'DR') and
                              all(result[k+'_switch']<=1/12 for k in 'SXT'))
    result['prediction_pass']=int(all(result[k+'_policy']>=.9 and result[k+'_gain']>=.10
                                      and result[k+'_drop']>=.025 for k in 'DR'))
    result['transfer_pass']=int(result['far']>=.85)
    result['ablation_pass']=int(result['signal']>=.20 and result['trial_effect']>=.20)
    result['utility_pass']=int(result['all_gain_stay']>=.03 and result['all_gain_replace']>=.03)
    result['pass']=int(all(v for k,v in result.items() if k.endswith('_pass')))
    return result


if __name__=='__main__':
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
    detail=[]
    rows=[evaluate(r,detail) for r in ROWS]
    summarize(rows,dest)
    write(dest/'episodes.csv',detail)
    for row in rows:
        print(row['seed'],*[row[k] for k in row if k.endswith('pass')],
              *[f"{row[k]:.6f}" for k in ('D_gain','R_gain','far','all_gain_stay','all_gain_replace')])
