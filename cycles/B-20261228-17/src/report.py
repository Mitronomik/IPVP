"""Aggregate by parent. Stories are paired within parent, never independent replications."""
from experiment import *
from scipy.stats import norm,t
def write(p,rows):
    with open(p,'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');writer.writeheader()
        writer.writerows(rows)
def wilson(s,n):
    z=norm.ppf(.975)
    centre=(s+z*z/2)/(n+z*z)
    dx=z*np.sqrt(s*(1-s/n)+z*z/4)/(n+z*z)
    return max(0.,centre-dx),min(1.,centre+dx)
def subset(rows,**args):
    return [r for r in rows if all(r[k]==v for k,v in args.items())]
def stats(group,out):
    d=out/group;d.mkdir(exist_ok=True,parents=True)
    stories=[];training=[];systems=[];summary=[];gaps=[];temporal=[];bindings=[]
    for i,person in enumerate(pool):
        if person['group']!=group:continue
        a,raw=read(archive(i));assert a['seed']==person['seed']
        stories+=evaluation(dict(**a,arrays=raw))
        runs=a['runs']
        train=raw['practice']
        for j in range(len(train)):
            x=train[j].mean(1)
            training.append(dict(seed=a['seed'],generation=j+1,centre_entering=x[0],mean=x.mean(),minimum=x.min(),maximum=x.max()))
        for ci,ctrl in enumerate(CONTROLLERS):
            rs=subset(stories,seed=a['seed'],controller=ctrl)
            assert len(rs)==4
            row=dict(seed=a['seed'],parent=a['parent'],stratum=a['stratum'],controller=ctrl)
            for key in ('stop','replace','return_ok','complete'):
                row[key]=sum(x[key] for x in rs)
                row[key+'_pass']=int(row[key]>=3)
            for key in ['stop_day','backup_day','first_test','first_difference','return_day']:
                row[key+'_n']=sum(x[key]>0 for x in rs)
            for key in ('tried_B','wrong_B','failed_A','backup_B','return_A','false_A','permanent_B','joint_A','joint_B',
                         'masked_agrees','without_backup_wait','without_backup_cost','without_backup_loss',
                         'loss_during','loss_restored','loss_permanent','truth_during','truth_restored','truth_permanent',
                         'paid_A_failed','paid_A_permanent','during_cost','restored_cost','permanent_cost','mean_loss'):
                row[key]=np.mean([x[key] for x in rs])
            systems.append(row)
            for j,m in enumerate(runs):
                start,end,k=m['start'],m['end'],m['target']
                act=raw[str(j)+'/action'][:,ci]
                h=act[:,0];f=act[:,1]
                recheck=np.flatnonzero(h[end:]==2)
                ix=end+int(recheck[0]) if len(recheck) else None
                if ix is not None:assert np.array_equal(h[:ix+1],f[:ix+1])
                def stable(v):
                    ok=np.convolve((v==2).astype(int),np.ones(16,int),mode='valid')>=14
                    return int(ok.any())
                without=act[:,3]
                bindings.append(dict(seed=a['seed'],stratum=a['stratum'],story=j,controller=ctrl,
                    B_late=int((h[end-80:end]==k).mean()>=.75),B_correct=int(rs[j]['joint_B']>=.75),
                    knows_B_but_not_uses=int(rs[j]['joint_B']>=.75 and rs[j]['backup_B']<.75),
                    no_A_after=int(ix is None),restored_prior_test=int(stable(h[end:])),
                    permanent_spurious=int(stable(f[end:])),selective_return=int(rs[j]['return_A']>=.8 and rs[j]['false_A']<=.10),
                    both=int(rs[j]['stop'] and rs[j]['replace']),no_backup_pass=int((without[-96:]==1).mean()>=.80),
                    use_stopped_A=int(rs[j]['failed_A']<=.1),stable_preserved=int(min(rs[j]['stable_A'],rs[j]['stable_final_A'])>=.8),
                    test_loss=raw[str(j)+'/loss'][ix,ci,0] if ix is not None else '',
                    matched_loss=raw[str(j)+'/loss'][ix,ci,1] if ix is not None else '',
                    different_next=int(h[ix+1]!=f[ix+1]) if ix is not None and ix+1<len(h) else ''))
        # Align all runs independently at both breaks.
        for event,idx,lo,hi in [('failure','start',-80,208),('repair','end',-80,192)]:
            for z in range(lo,hi,16):
                a16=np.stack([raw[f'{r}/action'][m[idx]+z:m[idx]+z+16] for r,m in enumerate(runs)])
                b16=a16==np.array([m['target'] for m in runs])[:,None,None,None]
                vals=[(v.mean((0,1))) for v in [a16==2,b16,a16==1,(a16>=3)&(~b16),a16==0]]
                for ci,ctrl in enumerate(CONTROLLERS):
                    for wi,world in enumerate(WORLDS):
                        temporal.append(dict(seed=a['seed'],stratum=a['stratum'],controller=ctrl,world=world,event=event,
                                             start=z+1,end=z+16,**{k:v[ci,wi] for k,v in zip(('A','B','wait','other_B','rotation'),vals)}))
    for st in ('16','16F'):
        for c in CONTROLLERS:
            ys=subset(systems,stratum=st,controller=c);n=len(ys)
            rs=subset(stories,stratum=st,controller=c)
            chk=subset(bindings,stratum=st,controller=c)
            rec=dict(stratum=st,controller=c,n=n,stories=len(rs))
            for k in ('stop','replace','return_ok','complete'):
                rec[k+'_systems']=sum(v[k+'_pass'] for v in ys)
                rec[k+'_stories']=sum(v[k] for v in ys)
            s=rec['complete_systems'];rec['low'],rec['high']=wilson(s,n)
            rec['supported']=int(s>=10) if n==13 else ''
            for k in list(ys[0])[17:]:
                rec[k]=np.mean([v[k] for v in ys])
            for k in ('stop_day','backup_day','first_test','first_difference','return_day'):
                obs=[v[k] for v in rs if v[k]>0]
                rec[k+'_count']=len(obs)
                rec[k+'_median']=np.median(obs) if obs else ''
                rec[k+'_max']=max(obs) if obs else ''
            for k in list(chk[0])[4:]:
                arr=[x[k] for x in chk if x[k]!='']
                rec[k]=sum(arr) if k not in ('test_loss','matched_loss') else np.mean(arr) if arr else ''
            summary.append(rec)
        for ctrl in ['continued','no_age','periodic']:
            for k in ('complete_pass','complete','failed_A','backup_B','return_A','false_A','mean_loss'):
                a,b=[subset(systems,stratum=st,controller=nm) for nm in ['memory',ctrl]]
                assert [v['seed'] for v in a]==[v['seed'] for v in b]
                gap=np.array([i[k]-j[k] for i,j in zip(a,b)],float)/(4 if k=='complete' else 1)
                m=gap.mean();e=gap.std(ddof=1)*t.ppf(.975,len(a)-1)/np.sqrt(len(a))
                gaps.append(dict(stratum=st,comparison='memory - '+ctrl,metric=k,n=len(a),difference=m,lower=m-e,upper=m+e,
                                 higher=int((gap>0).sum()),equal=int((gap==0).sum()),lower_count=int((gap<0).sum())))
    for tag,rows in [('stories',stories),('systems',systems),('summary',summary),('comparisons',gaps),('training',training),
                     ('curves',temporal),('checks',bindings)]:write(d/(tag+'.csv'),rows)
    for m in summary:
        print(group,m['stratum'],m['controller'],m['n'],'parents',*[m[k+'_systems'] for k in ('stop','replace','return_ok','complete')],
              'stories',*[m[k+'_stories'] for k in ('stop','replace','return_ok','complete')])
if __name__=='__main__':
    for group in ('pilot','main'):stats(group,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
