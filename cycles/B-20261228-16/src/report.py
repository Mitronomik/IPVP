"""Aggregate trained systems, not repeated test objects. No pilot enters confirmation."""
from exam import *
from scipy.stats import norm as gaussian,t
import csv
def export(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def interval(vals):
    a=np.asarray(vals,float);n=len(a);m=a.mean()
    e=t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n) if n>1 else 0
    return dict(n=n,mean=float(m),low=float(m-e),high=float(m+e),minimum=float(a.min()),maximum=float(a.max()))
def wilson(f,n):
    p=f/n;z=gaussian.ppf(.975)
    centre=p+z*z/(2*n);r=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [max(0,(centre-r)/(1+z*z/n)),min(1,(centre+r)/(1+z*z/n))]
def main(group,dest):
    wh=dest/group;wh.mkdir(exist_ok=True,parents=True)
    stats=[];curves=[];checks=[];weights=[];examples=[];wiring=[];delays=[];ablations=[]
    assert group in ['main','pilot']
    for i in (range(5) if group=='pilot' else range(5,21)):
        g,o=seeds(i)
        m,w=read(ROOT/f'artifacts/fit_{g}.zip')
        q,d=read(ROOT/f'artifacts/exam_{g}.zip')
        assert m['seed']==q['seed']==g
        cut=m['cut'];axes=w['axes'];total=cut+POST
        for key,a in w.items():
            if key.split('/')[-1] in ('W','b','V','v'):
                weights.append(dict(seed=g,member=key,sha256=hashlib.sha256(a.tobytes()).hexdigest()))
        rows=[summarize(i,w,d,arm) for arm in ARMS]
        ref=measures(d['reference'])
        test=criteria(rows)
        checks.append(test)
        for k,r in enumerate(rows):
            r['ref_joint']=ref['joint'] if k==0 else ''
            raw=w['pref'][:,k]
            r['pre_last64_false']=float((raw[cut-64:cut]!=0).mean())
            r['measured_extra']=int(((w['choice'][cut:,k,:]==2)&(raw[cut:,None]!=2)).sum())
            r['pre_old_est']=float(w['risk'][cut-64:cut,k,0].mean())
            r['early_old_est']=float(w['risk'][cut+64:cut+128,k,0].mean())
            r['late_old_est']=float(w['risk'][-64:,k,0].mean())
            r['late_probe_est']=float(w['risk'][-64:,k,2].mean())
            r['late_cost']=float(w['actual_loss'][-64:,k].mean())
            r['pre_distance']=float(abs(w['ability'][cut,k,0]-w['ability'][cut,k,1]))
            r['binding_energy']=float((d['actions'][k][:,axes]**2).sum()/2)
            for tag in ['first_no_old','first_new']:
                delays.append(dict(seed=g,arm=ARMS[k],event=tag,step=r[tag],observed=int(r[tag]>0)))
            for p in range(-224,POST,16):
                sl=slice(cut+p,cut+p+16)
                pred=raw[sl]
                vals=w['ability'][sl,k]
                curves.append(dict(seed=g,arm=ARMS[k],start=p+1,end=p+16,
                    old=(pred==0).mean(),defer=(pred==1).mean(),probe=(pred==2).mean(),
                    observed_loss=w['actual_loss'][sl,k].mean(),old_counterfactual=w['old_risk'][sl,k].mean(),
                    est_old=w['risk'][sl,k,0].mean(),est_defer=w['risk'][sl,k,1].mean(),est_probe=w['risk'][sl,k,2].mean(),
                    potential_distance=abs(vals[:,0]-vals[:,1]).mean(),uses=w['counts'][sl,k,2].sum()))
            if k==0:
                for j in range(6):
                    ablations.append(dict(seed=g,axis=j,relevant=int(j in axes),joint=r['deployed_joint'],removed=r[f'drop{j}_joint'],
                                     loss=r['deployed_joint']-r[f'drop{j}_joint']))
                wiring.append(dict(seed=g,axes=axes.tolist(),sign=int(w['sign']),choice=int(d['preferred'][k]),
                    u=d['actions'][k,0].tolist(),v=d['actions'][k,1].tolist(),
                    H1=d['h'][k,0],H2=d['h'][k,1],absolute_gap=r['amplitude'],
                    reference=d['ref_u'][int(d['ref_j'])].tolist(),reference_sign=int(d['ref_sign'])))
                success=(d['deployed'][0,:,0]<=.25)&(d['deployed'][0,:,1]>=.75)
                for target in [True,False]:
                    loc=np.flatnonzero(success==target)
                    if len(loc):
                        j=int(loc[0])
                        rec=dict(seed=g,stand=j,success=int(target),x=d['x'][2*j],
                           z0=d['exposures'][0,2*j].tolist(),z1=d['exposures'][0,2*j+1].tolist())
                        for lab in ['steady','blind','deployed','same','shuffle','reverse_sign','no_feedback']:
                            rec[lab]=(d[lab][j] if lab in ['steady','blind'] else d[lab][0,j]).tolist()
                        examples.append(rec)
        stats+=rows
    summaries=[]
    for arm in ARMS:
        sel=[r for r in stats if r['arm']==arm]
        for k in list(stats[0])[4:]:
            a=[r[k] for r in sel if r[k]!='' and (not k.startswith('first_') or r[k]!=-1)]
            if a:summaries.append(dict(arm=arm,metric=k,**interval(a)))
    counts={k:sum(r[k] for r in checks) for k in list(checks[0])[1:-1]}
    n=len(checks)
    result=dict(group=group,n=n,counts=counts,passed=(counts['all_pass']>=12 if group=='main' else None),
            wilson_95=wilson(counts['all_pass'],n),paired_gain=interval([r['gap'] for r in checks]),
            failed=[r['seed'] for r in checks if not r['all_pass']])
    for key,rs in [('conditions',stats),('summary',summaries),('criteria',checks),('weights',weights),('curves',curves),
                   ('delays',delays),('programs',wiring),('examples',examples),('axes',ablations)]:
        export(wh/(key+'.csv'),rs)
    (wh/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    print(group,result)
    for arm in ARMS:
        v={r['metric']:r['mean'] for r in summaries if r['arm']==arm}
        print(arm,' '.join('%s=%.5f'%(k,v[k]) for k in ['old_before','old_early','old_late','abstain_late','new_late','deployed_joint','amplitude','deployed_unsure','same_joint','shuffle_joint','early_old_est'] if k in v))
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
