"""One row per system. Distinguish diagnosis, decisions, prediction accuracy and payoff."""
import csv,sys
from pathlib import Path
import numpy as np
from scipy.stats import t
from cohort import ROOT,POOL
from learner import read

def endpoint(d):
    mode=d['mode']
    n=len(mode)
    rows=np.arange(n)
    out={}
    real=d['active']
    assert np.array_equal(d['twin_action'],real[3::4])
    assert np.array_equal(d['twin_truth'],~d['truth'][3::4])
    assert np.array_equal(d['alias'],real)
    payoff=np.c_[d['gross']-.15,np.zeros(n)]
    correct=np.c_[(d['gross']+1.)*.5,np.zeros(n)]
    for tag in ['active','shuffle','swap','empirical','costly','readout','shuffle_readout']:
        choice=d[tag]
        out[tag+'_match']=(mode==choice).mean()
        if 'readout' in tag:
            continue
        net=payoff[rows,choice]-(.60*(choice==0) if tag=='costly' else 0.)
        solved=correct[rows,choice]
        out[tag+'_pay']=net.mean()
        out[tag+'_correct']=solved.mean()
        out[tag+'_wrong']=((choice!=3)-solved).mean()
        out[tag+'_stop']=(choice==3).mean()
        for k,name in enumerate('DSMU'):
            use=mode==k
            out[tag+'_'+name+'_match']=(choice[use]==k).mean()
            out[tag+'_'+name+'_correct']=solved[use].mean()
            out[tag+'_'+name+'_pay']=net[use].mean()
    for k,name in enumerate('DSMU'):
        use=mode==k
        for j,code in enumerate('DSMU'):
            out['act_'+name+'_'+code]=(real[use]==j).mean()
            out['read_'+name+'_'+code]=(d['readout'][use]==j).mean()
    out['readout_and_action']=((mode==real)&(mode==d['readout'])).mean()
    out['empirical_advantage']=out['active_pay']-out['empirical_pay']
    out['empirical_match_delta']=out['active_match']-out['empirical_match']
    out['expert_pay']=payoff[rows,mode].mean()
    out['regret']=out['expert_pay']-out['active_pay']
    out['best_fixed_pay']=payoff.mean(0).max()
    out['uniform_pay']=payoff.mean()
    out['fixed_advantage']=out['active_pay']-out['best_fixed_pay']
    out['shuffle_drop']=out['active_match']-out['shuffle_match']
    out['swap_DS_match']=(d['swap'][mode<2]==mode[mode<2]).mean()
    out['natural_DS_match']=(real[mode<2]==mode[mode<2]).mean()
    out['D_inverted_to_backup']=(d['inverted']==1).mean()
    out['D_inverted_transition']=((real[::4]==0)&(d['inverted']==1)).mean()
    out['D_inverted_stop']=(d['inverted']==3).mean()
    out['D_inverted_stay']=(d['inverted']==0).mean()
    ig=np.where(d['inverted_answer']==d['truth'][::4,:,None],1.,-1.).mean(1)
    out['D_inverted_pay']=np.c_[ig-.15,np.zeros(n//4)][np.arange(n//4),d['inverted']].mean()
    out['D_inverted_always_backup']=(ig[:,1]-.15).mean()
    out['S_repaired_to_repeat']=(d['repaired']==0).mean()
    out['S_repaired_transition']=((real[1::4]==1)&(d['repaired']==0)).mean()
    out['D_expensive_backup']=(d['costly'][::4]==1).mean()
    out['D_expensive_transition']=((real[::4]==0)&(d['costly'][::4]==1)).mean()
    out['M_before']=(d['prior'][2::4]==d['truth'][2::4]).mean()
    out['M_after_forced']=correct[mode==2,2].mean()
    out['M_net_gain']=out['active_M_correct']-out['M_before']
    out['U_waste']=(real[3::4]!=3).mean()
    out['U_twins_joint']=float(np.mean(d['twin_action']==3))
    out['alias_equal']=float(np.mean(real[1::4]==d['alias'][1::4]))
    for k,choice in zip([4,8,16,32],d['short']):
        out['short_'+str(k)+'_match']=(mode==choice).mean()
        out['short_'+str(k)+'_pay']=payoff[rows,choice].mean()
        out['short_'+str(k)+'_U_stop']=(choice[3::4]==3).mean()
    gates=[out['active_match']>=.8,min(out['active_'+k+'_match'] for k in 'DSMU')>=.65,
           out['active_U_match']>=.8,out['readout_match']>=.75,out['fixed_advantage']>=.25,
           out['shuffle_drop']>=.3,out['D_inverted_transition']>=.7,out['active_M_correct']>=.8]
    out['pass']=int(all(gates))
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
        meta,d=read(ROOT/f"artifacts/run_{info['seed']}.zip")
        assert all(meta[k]==v for k,v in info.items())
        r=endpoint(d)
        rows.append(dict(**info,**r))
        print(info['seed'],r['pass'],*[f"{r[k]:.5f}" for k in
            ('active_match','active_D_match','active_S_match','active_M_match',
             'active_U_match','readout_match','fixed_advantage','shuffle_drop','D_inverted_transition')])
    summarize(rows,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
