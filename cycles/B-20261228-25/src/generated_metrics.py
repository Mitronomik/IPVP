"""Prespecified 25G assessment on matched fresh cases."""
import numpy as np
from pathlib import Path
import sys
from cohort import ROOT,POOL
from apparatus25 import start,predict,target
from learner import read,EDIT,COST
from generate import programs
from metrics import summarize
ARMS=['active','forced','frozen','random','swapped','lost','hidden','weak']

def score(d):
    f,key,orig,pre,world,meter,alarm=start(d['base'],d)
    ix=np.arange(len(f))//7
    inner=np.isin(f,[2,3,4])
    assert np.array_equal(pre,d['pre'])
    fresh=d['fresh'][ix]/10.
    archive=d['archive'][ix]/10.
    oldkey=np.where(f==2,(key+1)%8,key)
    for j in [0,1,3,4]:
        archive[f==j,:,j]=0.
    def mse(state,x,k):
        gap=predict(state,x,k,meter)-target(orig,x,k,world)
        return (gap*gap).mean(1)
    out={}
    for i,name in enumerate(['learned','initial']):
        code,_=programs(d['theta'][i])
        out[name+'_rank']=np.linalg.matrix_rank(code)
        out[name+'_cond']=np.linalg.cond(code)
        out[name+'_smin']=np.linalg.svd(code,compute_uv=False).min()
    for arm in ARMS:
        before=mse((orig+pre)/2 if arm=='weak' else pre,fresh,key)
        actual=d[arm+'_state']
        after=mse(actual,fresh,key)
        past=mse(actual,archive,oldkey)
        route=d[arm+'_route']
        loc=d[arm+'_loc']
        audited=route!=6
        changed=loc!=5
        independent=audited&(d['kind'][ix,route.clip(max=5)]==0)&(arm!='lost')
        located=(f==loc)&(f<5)
        preserved=past<=.0001
        clean=located&(after<=.1*before)&preserved
        success=clean&independent
        net=4*(before-after)-EDIT*changed-COST*audited
        for name,val in dict(before=before,after=after,audit=audited,independent=independent,
                             located=located,preserved=preserved,clean=clean,success=success,net=net,
                             changed=changed).items():
            out[arm+'_'+name]=val[inner].mean()
        if arm=='active':
            for j,name in enumerate('WSMPCBN'):
                for suffix,val in dict(success=success,changed=changed,audit=audited,located=located,
                                       after=after,preserved=preserved).items():
                    out[name+'_'+suffix]=val[f==j].mean()
            out['external_internal_edit']=np.isin(loc[f<=1],[2,3,4]).mean()
            out['reduction']=1-after[inner].mean()/before[inner].mean()
            out['overall_net']=net.mean()
    out['forced_gain']=out['forced_success']-out['frozen_success']
    out['random_gain']=out['active_success']-out['random_success']
    out['pass']=int(out['active_independent']>=.85 and out['active_success']>=.8 and
                    min(out[k+'_success'] for k in 'MPC')>=.7 and out['N_audit']<=.10 and
                    out['N_changed']<=.05 and out['B_changed']<=.05 and
                    out['external_internal_edit']<=.05 and out['forced_gain']>=.30)
    return out

if __name__=='__main__':
    rows=[]
    for info in POOL:
        meta,d=read(ROOT/f"artifacts/learned_{info['seed']}.zip")
        assert all(meta[k]==v for k,v in info.items())
        r=score(d)
        rows.append(dict(**info,**r))
        print(info['seed'],r['pass'],*[f"{r[k]:.5f}" for k in
            ('active_independent','active_success','N_audit','B_changed','N_changed','external_internal_edit',
             'forced_success','frozen_success','weak_success')])
    summarize(rows,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results','generated_')
