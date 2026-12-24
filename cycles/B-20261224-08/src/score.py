"""One row per independent set of weights. All decisions use only the last evaluation step."""
from world import *
import csv
from scipy.stats import norm,t
def table(dest,name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with open(dest/(name+'.csv'),'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)

def acc(p,y):return np.where(p==.5,.5,(p>.5)==y)
def confidence(p,y):return np.where(y,p,1.-p)
def weighted(x,mask):
    # Average within each world before averaging over eligible worlds.
    n=mask.sum(-1);use=n>0
    return ((x*mask).sum(-1)[use]/n[use]).mean() if use.any() else None
def wilson(x):
    p=x/16;z=norm.ppf(.975);rad=z*np.sqrt(p*(1-p)/16+z*z/1024)
    return dict(count=x,lower=max(0.,(p+z*z/32-rad)/(1+z*z/16)),upper=min(1.,(p+z*z/32+rad)/(1+z*z/16)))
def ci(x):
    x=np.asarray(x,float);assert len(x)==16
    rad=x.std(ddof=1)*t.ppf(.975,15)/4
    return dict(mean=x.mean(),lo=x.mean()-rad,hi=x.mean()+rad,positive=int((x>1e-12).sum()),negative=int((x< -1e-12).sum()))
def average(rows,keys):
    out=[]
    for group in dict.fromkeys(tuple(x[k] for k in keys) for x in rows):
        sub=[x for x in rows if tuple(x[k] for k in keys)==group]
        assert len(sub)==16
        vals={}
        for k in sub[0]:
            if k not in keys+['index']:
                v=[x[k] for x in sub if x[k] is not None]
                vals[k]=np.mean(v) if v else None
        out.append(dict(zip(keys,group),**vals))
    return out

def metrics(p,y,diff,cue,probed):
    ok=acc(p,y)
    return dict(accuracy=ok.mean(),all_four=(ok==1).all(1).mean(),brier=((p-y)**2).mean(),
          cue=weighted(ok,cue),changed=weighted(ok,diff),other_changed=weighted(ok,diff&~cue),
          unchanged=weighted(ok,~diff),tested=weighted(ok,probed),untested=weighted(ok,~probed),
          untested_changed=weighted(ok,~probed&diff),n_untested=int((~probed).sum()),
          n_untested_changed=int((~probed&diff).sum()),correct_untested_changed=int((ok*(~probed&diff)).sum()))

def compute(root=Path('artifacts'),dest=Path('results')):
    arm_rows=[];curves=[];cases=[];laws=[];runs=[];contr=[];examples=[]
    for i in range(16):
        seed=8100000+101*i
        path=root/f'train_{seed}.zip'
        mem,_=restore(path,seed)
        with zipfile.ZipFile(path) as z:
            meta=json.loads(z.read('metadata.json'))
            err=get(z,'loss_m')
            run=dict(index=i,seed=seed,seconds_train=meta['runtime'],first100=err[:100].mean(),last100=err[-100:].mean())
        with zipfile.ZipFile(root/f'test_{seed}.zip') as z:
            r=lambda k:get(z,k)
            meta=json.loads(z.read('metadata.json'))
            runs.append(dict(**run,seconds_test=meta['runtime'],world=meta['world'],status=meta['status']))
            law=r('world/law');q=r('world/available')^1;initial=1-q%2
            y=response(law[:,None],q)
            diff=initial!=y;cue=(np.arange(4)==r('world/alarm')[:,None])
            assert (cue<=diff).all()
            def select(pred):return np.take_along_axis(pred,q,axis=1).astype(float)
            pred={name:np.take_along_axis(r(name+'/pred'),q[None],axis=2).astype(float) for name in ARMS}
            p=pred['change'];f=pred['fault'];s=pred['stable']
            assert np.array_equal(f[:2],p[:2])
            mask=r('change/counts')>0
            active_seen=mask|cue
            prob0=weighted(confidence(p[0],initial),cue)
            prob1=weighted(confidence(p[1],initial),cue)
            stable1=weighted(confidence(s[1],initial),cue)
            first=lambda name:(r(name+'/actions')[0]==r('world/alarm')+1).mean()
            first_active=first('change');first_control=first('stable')
            baseline=acc(p[0],initial).mean()
            before=weighted(acc(p[0],y),diff)
            r0=metrics(p[-1],y,diff,cue,active_seen)
            correct_fault=weighted(acc(f[-1],initial),cue)
            correct_stable=acc(s[-1],initial).mean()
            both=weighted((acc(p[-1],y)==1)&(acc(f[-1],initial)==1),cue)
            mv={}
            for arm in ARMS:
                target=initial if arm in ('fault','stable','replay_old') else y
                final=pred[arm][-1]
                nums=r(arm+'/counts');seen=(nums>0)|cue
                vals=metrics(final,target,diff,cue,seen)
                mv[arm]=vals
                arm_rows.append(dict(index=i,arm=arm,first_cue=first(arm),probes=nums.sum(1).mean(),
                   distinct=(nums>0).sum(1).mean(),**vals))
                if arm in ('change','stable','fault','blind'):
                    actions=r(arm+'/actions')
                    for j,snap in enumerate(pred[arm]):
                        cur=acc(snap,target)
                        curves.append(dict(index=i,arm=arm,round=j-1,accuracy=cur.mean(),
                            cue=weighted(cur,cue),changed=weighted(cur,diff),other_changed=weighted(cur,diff&~cue),
                            unchanged=weighted(cur,~diff),p_old=weighted(confidence(snap,initial),cue),
                            all_four=(cur==1).all(1).mean(),probes=(actions[:max(0,j-1)]>0).sum(0).mean()))
            # Oracle is supplied the family structure. It cannot tell a first isolated fault from a change.
            simple=np.where(active_seen,y,initial)
            repeat=np.where(active_seen,1-y,initial)
            passive=select(mem.predict(replay(mem,r('world/past'),r('change/observed'))))
            assert np.array_equal(passive,p[-1])
            interventions=dict(before=p[0],one_event=p[1],no_update=np.tile(initial,(1,1)),reset=select(mem.predict(np.zeros((W,D),mem.dtype))),
                     fault_memory=f[-1],fixed_actions_old=pred['replay_old'][-1],same_record=passive,
                     raw_copy=repeat,last_relation=simple,flip_all=1-initial)
            for tag,v in interventions.items():
                m=metrics(v,y,diff,cue,active_seen);mv[tag]=m
                arm_rows.append(dict(index=i,arm=tag,first_cue=None,probes=None,distinct=None,**m))
            perlaw=[]
            for l in UNSEEN:
                use=law==l
                sub=metrics(p[-1][use],y[use],diff[use],cue[use],active_seen[use])
                perlaw.append(sub['accuracy'])
                laws.append(dict(index=i,law=int(l),**sub))
            det=(baseline>=.9 and stable1-prob1>=.10 and first_active>=.6 and first_active-first_control>=.25)
            rev=(r0['changed']>=.85 and r0['changed']-before>=.5 and correct_fault>=.9 and correct_stable>=.9)
            transfer=(r0['other_changed']>=.85 and r0['unchanged']>=.90 and min(perlaw)>=.80)
            cases.append(dict(index=i,pre=baseline,old_past=prob0,old_conflict=prob1,old_stable=stable1,drop=stable1-prob1,
                probe=first_active,probe_stable=first_control,selectivity=first_active-first_control,changed_before=before,
                changed_after=r0['changed'],revision_gain=r0['changed']-before,fault=correct_fault,stable=correct_stable,
                paired_cue=both,other_changed=r0['other_changed'],unchanged=r0['unchanged'],worst_law=min(perlaw),
                D=int(det),R=int(rev),T=int(transfer),joint=int(det and rev and transfer)))
            row=dict(index=i)
            for arm in ['random','balanced','uncertain','fault_memory','fixed_actions_old','one_event','blind','last_relation','raw_copy','no_update']:
                row['over_'+arm]=r0['accuracy']-mv[arm]['accuracy']
            contr.append(row)
            # Fixed first world. Include the same objects even if an agent fails.
            if i==0:
                for arm in ['change','fault','stable','blind']:
                    act=r(arm+'/actions')[:,0];obs=r(arm+'/observed')[:,0]
                    target=initial if arm in ['fault','stable'] else y
                    for j,v in enumerate(pred[arm]):
                        symbol=int(obs[j-1]) if j else 255
                        examples.append(dict(arm=arm,round=j-1,law=int(law[0]),cue_type=int(r('world/alarm')[0]),
                            kind=(None if symbol==255 else symbol%8//2),feature=(None if symbol==255 else symbol%2),
                            observed=(None if symbol==255 else symbol//8),**{'feature_'+str(k):int(q[0,k]%2) for k in range(4)},
                            **{'truth_'+str(k):int(target[0,k]) for k in range(4)},**{'p1_'+str(k):v[0,k] for k in range(4)}))
    result={k:wilson(sum(x[k] for x in cases)) for k in ['D','R','T','joint']}
    result['pass']=result['joint']['count']>=12
    (dest/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    comparisons=[dict(contrast=k,**ci([r[k] for r in contr])) for k in contr[0] if k!='index']
    for fn,rows in [('runs',runs),('criteria',cases),('criteria-means',average(cases,[])),('individual',arm_rows),
                    ('means',average(arm_rows,['arm'])),('timeline',curves),('timeline-means',average(curves,['arm','round'])),
                    ('by-law',laws),('law-means',average(laws,['law'])),('differences',contr),('contrasts',comparisons),('example',examples)]:
        table(dest,fn,rows)
    print(result)
if __name__=='__main__':compute()
