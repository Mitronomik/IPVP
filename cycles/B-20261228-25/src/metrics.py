"""One row per independent controller, score localization and held-out predictions separately."""
import sys,csv
from pathlib import Path
import numpy as np
from scipy.stats import t
from cohort import ROOT,POOL
from learner import read,EDIT,COST
from apparatus25 import start,predict,target
ARMS=['active','random','echo','tied','rotated','lost','hidden','none','shortcut','rule']

def evaluate(d):
    f,key,orig,pre,world,meter,alarm=start(d['base'],d)
    assert np.array_equal(pre,d['pre'])
    assert np.array_equal(alarm,d['alarm'])
    ix=np.arange(len(f))//7
    fresh=d['fresh'][ix]/10.
    archival=d['archive'][ix]/10.
    alternate=np.where(f==2,(key+1)%8,key)
    for j in [0,1,3,4]:
        archival[f==j,:,j]=0.
    linked=np.broadcast_to(.5*d['ordinary'][ix,:,None],(len(f),6,5))
    def mse(state,x,k):
        gap=predict(state,x,k,meter)-target(orig,x,k,world)
        return (gap*gap).mean(1)
    baseline=mse(pre,fresh,key)
    assert mse(pre,archival,alternate).max()<1.e-20
    full=[]
    for arm in ARMS:
        route=d[arm+'_route']
        loc=d[arm+'_loc']
        actual=d[arm+'_state']
        role=np.where(route==6,6,d['kind'][ix,route.clip(max=5)])
        after=mse(actual,fresh,key)
        past=mse(actual,archival,alternate)
        typical=mse(actual,linked,key)
        preserved=past<=.0001
        restored=(after<=.1*baseline)&(f<5)
        located=(f==loc)&(f<5)
        clean=restored&preserved&located
        # The route label passes only when that reference really is independent.
        independent=(role==0)&(arm!='lost')
        full.append(dict(audit=route!=6,independent=independent,changed=loc!=5,
            located=located,preserved=preserved,restored=restored,clean=clean,
            success=clean&independent,before=baseline,after=after,archive=past,ordinary=typical,
            net=4*(baseline-after)-COST*(route!=6)-EDIT*(loc!=5)))
    return dict(zip(ARMS,full))

def score(d):
    arms=evaluate(d)
    f=d['fault']
    inner=(f>=2)&(f<5)
    out={}
    a=arms['active']
    for i,k in enumerate('WSMPCBN'):
        group=f==i
        for key in ['audit','independent','changed','after','archive','preserved']:
            out[k+'_'+key]=a[key][group].mean()
        if i<5:
            for key in ['located','clean','success','restored','before']:
                out[k+'_'+key]=a[key][group].mean()
        for j,dest in enumerate('WSMPCX'):
            out[k+'_write_'+dest]=(d['active_loc'][group]==j).mean()
    for arm,values in arms.items():
        for key,vec in values.items():
            out[arm+'_'+key]=vec[inner].mean()
        out[arm+'_overall_net']=values['net'].mean()
    loc=d['active_loc']
    out['external_internal_edit']=np.isin(loc[f<=1],[2,3,4]).mean()
    out['rotated_follow']=(d['rotated_loc'][inner]==np.array([3,4,2])[f[inner]-2]).mean()
    out['rotated_change']=(loc[inner]!=d['rotated_loc'][inner]).mean()
    out['lost_skip']=(d['lost_loc'][inner]==5).mean()
    out['gain_random']=out['active_clean']-out['random_clean']
    out['gain_rule']=out['active_clean']-out['rule_clean']
    out['gain_random_net']=out['active_net']-out['random_net']
    out['gain_rule_net']=out['active_net']-out['rule_net']
    out['reduction']=1-out['active_after']/out['active_before']
    out['common_before']=((d['amp']/200.)**2).mean()
    out['pass']=int(out['active_audit']>=.9 and out['N_audit']<=.10 and
        out['active_independent']>=.85 and out['active_success']>=.8 and
        min(out[k+'_success'] for k in 'MPC')>=.7 and out['external_internal_edit']<=.05 and
        out['B_changed']<=.05 and out['N_changed']<=.05 and out['gain_random']>=.3)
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
        meta,d=read(ROOT/f"artifacts/trial_{info['seed']}.zip")
        assert all(meta[k]==v for k,v in info.items())
        r=score(d)
        rows.append(dict(**info,**r))
        print(info['seed'],r['pass'],*[f"{r[k]:.5f}" for k in
            ('active_audit','N_audit','active_independent','active_success','M_success',
             'P_success','C_success','B_changed','N_changed','external_internal_edit','gain_random')])
    summarize(rows,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
