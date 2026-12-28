"""One row per trained system. Counterfactuals share histories, tasks and noise."""
import sys,csv
from pathlib import Path
import numpy as np
from scipy.stats import t
from world import ROOT,POOL,read,states
ARMS=['active','skip','schedule','repeat','swap','stable','blind','shared','noisy','rule']

def score(d):
    n=len(d['fault'])
    k=np.arange(4*n)
    j=d['fault'][k//4]
    i=k[::4]
    h=d['history']
    assert (h[i]==h[i+1]).all() and (h[i]==h[i+2]).all()
    pre,post=states(d['decoder'],d,d['active_loc'])
    assert np.array_equal(pre,d['pre']) and np.array_equal(post,d['post'])
    unaffected=np.arange(5)!=j[i,None]
    same=(d['pre_future'][i]==d['post_future'][i]).all(2)
    kept=(same|~unaffected).all(1)
    def rate(tag):
        return np.unpackbits(d[tag+'_ok'],axis=-1)[i,j[i]].mean(1)
    outcome=rate('post')
    restored=(post[i]==d['decoder']).all((1,2))
    transfer=d['post_mixed'][i]<=.2*d['pre_mixed'][i]
    # Every active correct edit must meet the transfer criteria. Compute the
    # counterfactual directly from the parent for all arms, including no test.
    from world import examine
    base=np.broadcast_to(d['decoder'],pre.shape)
    base_step,base_ok,base_err=examine(d['code'],d['decoder'],d,base)
    base_kept=(((d['pre_future'][i]==base_step[i]).all(2))|~unaffected).all(1)
    valid=base_kept&(base_ok[i,j[i]].mean(1)>=.90)&(base_err[i]<=.2*d['pre_mixed'][i])
    out=dict(before=rate('pre').mean(),after=outcome.mean(),outside=rate('outside').mean(),
             outside_removed=rate('pre').mean(),coupled_before=d['pre_mixed'][i].mean(),
             coupled_after=d['post_mixed'][i].mean(),retention=kept.mean(),valid=valid.mean(),
             active_preserved=np.mean((post[1::4]==d['decoder']).all((1,2))))
    for arm in ARMS:
        p=d[arm+'_plan']
        loc=d[arm+'_loc']
        paid=p<10
        useful=p[i]==2*j[i]+1
        exact=loc[i]==j[i]
        clean=exact&valid
        if arm=='active':
            assert np.array_equal(exact,restored)
            assert np.array_equal(clean,restored&transfer&kept&(outcome>=.90))
        record=dict(paid=paid.mean(),I_paid=paid[i].mean(),I_right=useful.mean(),
                    I_exact=exact.mean(),I_wrong=((loc[i]!=5)&~exact).mean(),
                    I_clean=clean.mean(),I_full=(clean&useful).mean(),
                    W_edit=(loc[i+1]!=5).mean(),T_edit=(loc[i+2]!=5).mean(),
                    N_edit=(loc[i+3]!=5).mean(),N_paid=paid[i+3].mean(),
                    specificity=((loc[i]==j[i])&(loc[i+1]==5)&(loc[i+2]==5)&(loc[i+3]==5)).mean())
        out.update({arm+'_'+key:v for key,v in record.items()})
    assert out['active_paid']==out['schedule_paid']
    for tag in ['skip','schedule','rule']:
        out['gain_'+tag]=out['active_I_clean']-out[tag+'_I_clean']
    out['pass']=int(out['active_I_right']>=.80 and out['active_I_full']>=.75 and
        max(out['active_'+m+'_edit'] for m in 'WTN')<=.05 and out['active_N_paid']<=.15 and
        out['gain_skip']>=.30 and out['gain_schedule']>=.25)
    return out

def write(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:f'{v:.10f}' if isinstance(v,float) else v for k,v in row.items()})

def interval(y,binary):
    n=len(y)
    mean=np.mean(y)
    if binary:
        z=1.959963984540054
        d=1+z*z/n
        center=(mean+z*z/(2*n))/d
        half=z*np.sqrt(mean*(1-mean)/n+z*z/(4*n*n))/d
        return mean,max(0.,center-half),min(1.,center+half)
    half=t.ppf(.975,n-1)*np.std(y,ddof=1)/np.sqrt(n)
    return mean,mean-half,mean+half

def summarize(rows,dest,prefix=''):
    write(dest/(prefix+'systems.csv'),rows)
    summary=[]
    for g in ('16','16F','pilot'):
        subset=[r for r in rows if (r['origin'] if r['group']=='main' else 'pilot')==g]
        assert len(subset)=={'16':13,'16F':4,'pilot':7}[g]
        for k in rows[0]:
            if k in POOL[0]:
                continue
            values=np.array([r[k] for r in subset])
            mean,lo,hi=interval(values,k=='pass' or k.endswith('_pass'))
            summary.append(dict(group=g,metric=k,n=len(values),mean=mean,lo=lo,hi=hi,
                                minimum=min(values),maximum=max(values)))
    write(dest/(prefix+'summary.csv'),summary)

if __name__=='__main__':
    rows=[]
    for info in POOL:
        meta,d=read(ROOT/f"artifacts/loop_{info['seed']}.zip")
        assert all(meta[k]==v for k,v in info.items())
        r=score(d)
        rows.append(dict(**info,**r))
        print(info['seed'],r['pass'],*[f"{r[k]:.6f}" for k in
            ('active_I_right','active_I_full','active_W_edit','active_T_edit','active_N_edit',
             'active_N_paid','gain_skip','gain_schedule','shared_W_edit','noisy_I_full')])
    summarize(rows,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
