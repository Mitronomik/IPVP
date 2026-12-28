"""Saved predictions only. Exact population law conditional on regime and roles."""
import numpy as np
from pathlib import Path
import csv,json
out=Path('results')
out.mkdir(exist_ok=True)
def load(name):
    with np.load(f'raw/{name}.npz') as f: return dict(f)
def export(name,rows):
    with open(out/(name+'.csv'),'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
def ci(d):
    m=d.mean()
    w=1.96*d.std(ddof=1)/np.sqrt(len(d))
    return m,m-w,m+w
def truth(r,role):
    # axes N, candidate, pair correct, candidate agrees
    p=np.zeros((*role.shape,2,2))
    acc=np.array([.8,.7,.5])[role]
    for y,py in enumerate([.04,.64]):
        agree=acc if y else 1-acc
        common=np.array([.2,.8])[y]*r
        mass=py*(1-r)
        p[:,:,y,1]=mass*agree+common*np.where(role==0,1,agree)
        p[:,:,y,0]=mass*(1-agree)+common*np.where(role==0,0,1-agree)
    p/=.68+.32*r
    assert np.allclose(p.sum((2,3)),1)
    return p
def risk(p,belief):
    return (p[:,:,0]*belief**2+p[:,:,1]*(1-belief)**2).sum(2)
def posterior(q):
    return q[:,:,1]/np.where(q.sum(2)>0,q.sum(2),1.)
def cal(p,y,stem):
    idx=np.minimum((p*20).astype(int),19)
    for i in range(20):
        ix=idx==i
        calibration.append(dict(**stem,bin_low=i/20,n=ix.sum(),
              forecast=p[ix].mean() if ix.any() else '',actual=y[ix].mean() if ix.any() else ''))
train=load('train')
blind=train['right'].mean()
assert (train['target']==2*train['right']+train['agree'][np.arange(65536),train['query']]).all()
metrics=[]; responses=[]; calibration=[]; scores=[]; decisions={}; policies=[]
for s in (11,23,37):
    for k in (0,4,6,8,10,'stale'):
        head=dict(seed=s,case=k)
        d=load(f'panel_{k}')
        f=load(f'forecast_{s}_{10 if k=="stale" else k}')
        roles=d['role']
        r=d['k'][0]/10
        y=d['right'].astype(float)
        idx=np.arange(len(y))
        a=f['query']
        selected=roles[idx,a]
        j=f['joint']
        p=truth(r,roles)
        ref=(.64+.16*r)/(.68+.32*r)
        estimates=posterior(j)
        post=np.take_along_axis(estimates,d['agree'].astype(int)[:,:,None],axis=-1)[:,:,0]
        before=f['prior']
        after=post[idx,a]
        all_errors=(post-y[:,None])**2
        sq=all_errors[idx,a]
        risk_net=risk(p,estimates)
        oracle=risk(p,posterior(p))
        best=oracle.argmin(1)
        discord=(d['h']@((np.arange(32)[:,None]>>np.arange(1,5))&1)).argmax(1)
        sh=f['shared_error']
        detection=np.where(roles==0,sh,np.inf).min(1)>np.where(roles!=0,sh,-np.inf).max(1)
        lo=load(f'forecast_{s}_0')['prior']
        both=(before<blind)&(lo>blind)
        agree=d['agree'][idx,a]
        conflict=(selected==1)&~agree
        gain,l,u=ci(all_errors.mean(1)-sq)
        improve,il,iu=ci((before-y)**2-sq)
        m=dict(**head,accuracy=y.mean(),truth=ref,pre=before.mean(),post=after.mean(),
               blind=blind,lower_than_blind=(before<blind).mean(),
               delta0=(lo-before).mean(),both=both.mean(),rank_family=detection.mean(),
               family=(selected==0).mean(),useful=(selected==1).mean(),noise=(selected==2).mean(),
               n_conflict=conflict.sum(),lower_on_conflict=(after[conflict]<before[conflict]).mean() if conflict.any() else None,
               brier_blind=((blind-y)**2).mean(),brier_naive=((16/17-y)**2).mean(),
               pre_brier=((before-y)**2).mean(),post_brier=sq.mean(),
               uniform=all_errors.mean(),benefit=gain,ci_low=l,ci_high=u,
               improvement=improve,pre_lo=il,pre_hi=iu,expected_pre=(ref*(1-ref)+(before-ref)**2).mean(),
               expected_post=risk_net[idx,a].mean(),expected_uniform=risk_net.mean(),
               expected_best=oracle.min(1).mean(),chosen_optimal_loss=oracle[idx,a].mean(),
               brier_discord=all_errors[idx,discord].mean(),expected_discord=risk_net[idx,discord].mean(),
               discord_useful=(roles[idx,discord]==1).mean(),discord_noise=(roles[idx,discord]==2).mean())
        metrics.append(m)
        if k==10:
            decisions[s]=dict(detection=bool(m['rank_family']>.85),
                revision=bool(m['both']>.85 and m['delta0']>.08 and abs(before.mean()-ref)<=.03 and abs(lo.mean()-16/17)<=.03),
                acquisition=bool(m['useful']>.75 and gain>.004 and improve>0),
                conflict=bool(conflict.any() and m['lower_on_conflict']>.9))
        for name,prob in [('before',before),('after',after)]:
            cal(prob,y,dict(**head,phase=name))
        for t in range(3):
            use=roles==t
            scores.append(dict(**head,role=t,shared=sh[use].mean(),actual_shared=(p[:,:,0,1]/p[:,:,0].sum(2))[use].mean(),
                           predicted_gain=f['gain'][use].mean(),true_gain=ref*(1-ref)-oracle[use].mean()))
            for z in range(2):
                g=(selected==t)&(agree==z)
                if g.any():
                    responses.append(dict(**head,role=t,agree=z,n=g.sum(),right=y[g].mean(),
                                before=before[g].mean(),after=after[g].mean(),true=posterior(p)[idx[g],a[g],z].mean(),
                                lower=(after[g]<before[g]).mean()))
        for name,action in [('net',a),('max_disagreement',discord),('oracle',best)]:
            policies.append(dict(**head,policy=name,family=(roles[idx,action]==0).mean(),
                useful=(roles[idx,action]==1).mean(),noise=(roles[idx,action]==2).mean(),
                risk_net=risk_net[idx,action].mean(),risk_correct_posterior=oracle[idx,action].mean()))
        print(s,k,*[round(m[x],5) for x in ('pre','rank_family','both','family','useful','noise','pre_brier','post_brier','benefit','ci_low','expected_post')])
for key,rows in [('metrics',metrics),('responses',responses),('calibration',calibration),('dependence',scores),('policies',policies)]: export(key,rows)
(out/'criteria.json').write_text(json.dumps(decisions,indent=2)+'\n')
print(blind,decisions)
