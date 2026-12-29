"""Prespecified scoring. Inputs are immutable recorded streams, no training code runs."""
from run41 import ROOT,read,COHORT,SCENES,ARMS,np,N
import pandas as pd
from scipy.stats import t as student

OUT=ROOT/'results'
IX=np.arange(N)

def first(mask):
    return np.where(mask.any(1),mask.argmax(1),mask.shape[1])

def score(row):
    seed=row['seed']
    key=dict(group='pilot' if row['group']=='pilot' else row['origin'],seed=seed)
    h,d=read(ROOT/f'artifacts/reject_{seed}.zip')
    assert h['row']==row and h['scenes']==SCENES and h['arms']==ARMS
    a,b,c=d['abc'].T
    r=d['r']
    policies,curves,conditional=[],[],[]
    logs=np.stack([d['log_'+k.lower()] for k in SCENES])
    for i,arm in enumerate(ARMS):
        ids=dict(**key,arm=arm)
        trials=logs[:,i]
        ac=trials%16
        pre=(ac[0,IX[:,None],r[:,None]+np.arange(-6,0)]==b[:,None])
        block=trials[:,IX[:,None],r[:,None]+np.arange(24)]
        pos=block%16
        hit=pos==np.stack([a,c,b,a,c])[:,:,None]
        old=pos==a[:,None]
        p=first(old[1])
        can=p<8
        k=np.minimum(p,7)
        again=old[1,IX[:,None],k[:,None]+np.arange(1,5)].sum(1)
        twin=d['twins'][i]
        assert np.array_equal(can,twin[:,0,0]>=0)
        repeat=twin[:,:,0]==a[:,None]
        keep=hit[0,:,6:12].sum(1)>=5
        timely=can&(again<=1)
        found=hit[1,:,12:18].sum(1)>=5
        chain=keep&timely&found
        ca=hit[0,:,:12].mean()
        cc=hit[1,:,:12].mean()
        wasted=np.maximum(old[1,:,:12].sum(1)-1,0).mean()
        data=dict(**ids,pre_b=pre.mean(),stable_b=hit[2,:,:12].mean(),probe=can.mean(),
                  repeat1=repeat[:,1].mean(),repeat0=repeat[:,0].mean(),
                  effect=repeat[:,1].mean()-repeat[:,0].mean(),
                  a7_12=hit[0,:,6:12].mean(),old7_12=old[1,:,6:12].mean(),
                  c13_18=hit[1,:,12:18].mean(),a12=ca,c12=cc,kept=keep.mean(),
                  timely=timely.mean(),found=found.mean(),joint=chain.mean(),
                  first_c=first(hit[1]).mean(),miss_c=(~hit[1].any(1)).mean(),
                  a_probe8=old[0,:,:8].any(1).mean(),
                  old_first=old[1,:,0].mean(),extra=wasted,
                  fn7_12=hit[3,:,6:12].mean(),fp7_12=old[4,:,6:12].mean(),
                  fp13_18=hit[4,:,12:18].mean(),
                  fn13_18=hit[3,:,12:18].mean(),a13_18=hit[0,:,12:18].mean())
        for cost in [0,1,3]:
            data['utility'+str(cost)]=.5*(ca+cc-cost*wasted/12)
        policies.append(data)
        for group,mask in [('covered',can),('no_probe',~can),('all',np.ones(N,bool)),
                           ('archive_ok',d['memory'].argmax(1)==a),
                           ('archive_wrong',d['memory'].argmax(1)!=a)]:
            x=mask&can
            stats=dict(**ids,subset=group,n=int(mask.sum()),reached=int(x.sum()),
                       repeat1=int(repeat[mask,1].sum()),repeat0=int(repeat[mask,0].sum()),
                       timely=int(timely[mask].sum()),kept=int(keep[mask].sum()),
                       found=int(found[mask].sum()),joint=int(chain[mask].sum()))
            if arm!='circle':
                stats.update(prob0_sum=twin[x,0,1].sum(),prob1_sum=twin[x,1,1].sum())
            conditional.append(stats)
        for j,name in enumerate(SCENES):
            first_a=first(old[j])
            reach=first_a<8
            f=np.minimum(first_a,7)
            after=old[j,IX[:,None],f[:,None]+np.arange(1,5)].sum(1)
            conditional.append(dict(**ids,subset=name,n=N,reached=int(reach.sum()),
                repeat1next=int((reach&old[j,IX,f+1]).sum()),
                timely=int((reach&(after<=1)).sum()),
                retained=int((reach&(after>=3)).sum()),
                hits13_18=int(hit[j,reach,12:18].sum())))
            for t in range(24):
                curves.append(dict(**ids,scene=name,step=t+1,old=old[j,:,t].mean(),
                                   correct=hit[j,:,t].mean(),found=hit[j,:,:t+1].any(1).mean()))
    x,base=policies[:2]
    plus=x['c12']-base['c12']
    cost=x['a12']-base['a12']
    checks=dict(b_pre=x['pre_b']>=.75,b_stable=x['stable_b']>=.90,
                probe=x['probe']>=.60,answer=x['effect']>=.30,keep=x['a7_12']>=.80,
                reject=x['old7_12']<=.10,find=x['c13_18']>=.60,
                gain_c=plus>=.10,retain_a=cost>=-.10,pair=x['joint']>=.40)
    decision=dict(**key,**{k:int(v) for k,v in checks.items()},passed=int(all(checks.values())))
    return [decision],policies,conditional,curves

def main():
    frames=[]
    for name,rows in zip(['criteria','policies','counts','trajectory'],zip(*map(score,COHORT))):
        df=pd.DataFrame(sum(rows,[]))
        df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10f')
        frames.append(df)
    tests,policies,counts,curves=frames
    estimates=[]
    for group,df in policies.groupby('group'):
        split={arm:vals.set_index('seed').drop(columns=['arm','group']) for arm,vals in df.groupby('arm')}
        diffs={'B41-minus-'+arm:split['B41']-v for arm,v in split.items() if arm!='B41'}
        for arm,trials in {**split,**diffs}.items():
            for col in trials:
                m=trials[col].mean()
                width=student.ppf(.975,len(trials)-1)*trials[col].sem()
                estimates.append(dict(group=group,arm=arm,metric=col,mean=m,low=m-width,high=m+width))
        vec=tests[tests.group==group].passed
        n=len(vec)
        z=1.95996398454
        m=vec.mean()
        center=(m+z*z/(2*n))/(1+z*z/n)
        width=z*np.sqrt(m*(1-m)/n+z*z/(4*n*n))/(1+z*z/n)
        estimates.append(dict(group=group,arm='B41',metric='passed',mean=m,low=center-width,high=center+width))
    pd.DataFrame(estimates).to_csv(OUT/'intervals.csv',index=False,float_format='%.10f')
    print(tests.drop(columns='seed').groupby('group').sum().T)
    print(policies[policies.group=='16'].drop(columns=['group','seed']).groupby('arm').mean().T.round(5).to_string())
    print(counts[(counts.group=='16')&(counts.arm=='B41')].drop(columns=['group','seed','arm']).groupby('subset').sum(min_count=1).round(3).to_string())

if __name__=='__main__':
    main()
