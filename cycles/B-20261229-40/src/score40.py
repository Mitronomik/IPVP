"""Read-only scoring of frozen arrays. All time offsets start at zero."""
from run40 import ROOT,COHORT,SCENES,ARMS,N,read,np
import pandas as pd
from scipy.stats import t as student

OUT=ROOT/'results'
def span(x,start,l,h):
    return x[np.arange(N)[:,None],start[:,None]+np.arange(l,h)]

def first(x):
    return np.where(x.any(1),x.argmax(1),x.shape[1])

def score(row):
    seed=row['seed']
    meta,d=read(ROOT/f'artifacts/memory_{seed}.zip')
    assert meta['row']==row and meta['arms']==ARMS and meta['scenes']==SCENES
    group='pilot' if row['group']=='pilot' else row['origin']
    key=dict(group=group,seed=seed)
    logs=np.stack([d['log_'+k.lower()] for k in SCENES])
    ac,y=logs%16,logs//16
    A,B,C=d['abc'].T
    s,r=d['s'],d['r']
    good=d['memory'].argmax(1)==A
    gate=np.stack([d['gate_'+k.lower()].astype(float) for k in SCENES])
    is_a=ac==A[:,None]
    hit=ac==d['loc'][:,None]
    summary=[]
    for i,arm in enumerate(ARMS):
        early=span(hit[0,i],s,0,16)
        probe=span(is_a[0,i],r,0,12)
        signal=probe & (span(y[0,i],r,0,12)==1)
        vals=dict(aaa=hit[3,i].mean(),b16=early.mean(),b_last=span(hit[0,i],r,-6,0).mean(),
                  old16=span(is_a[0,i],s,0,16).mean(),at_r=probe[:,0].mean(),
                  find4=probe[:,:4].any(1).mean(),signal4=signal[:,:4].any(1).mean(),
                  wait=first(probe).mean(),wait_signal=first(signal).mean(),
                  gap6=span(hit[4,i],s,2,8).mean())
        for k,name in enumerate(['a','b','c']):
            vals[name+'12']=span(hit[k,i],r,0,12).mean()
            vals[name+'_late']=span(hit[k,i],r,6,12).mean()
            vals['old_'+name]=span(is_a[k,i],r,6,12).mean()
            vals['all_'+name]=hit[k,i].mean()
        summary.append(dict(**key,arm=arm,**vals))
    p=summary[0]
    g_b,g_stable=[span(gate[k],r,-6,0).mean(1) for k in [0,3]]
    g_a,g_abb,g_c=[span(gate[k],r,6,12).mean(1) for k in [0,1,2]]
    drop=g_stable-g_b
    rise=g_a-g_abb
    times,cut=[first(span(is_a[0,i],r,0,12)) for i in [0,5]]
    prev=np.column_stack([d['warm_act'][:,-1]==A,is_a[0,0]])
    steps=dict(formed=span(prev,s+1,-4,0).sum(1)>=3,
               shifted=span(hit[0,0],r,-6,0).sum(1)>=5,
               reduced=drop>=.20,
               faster=(times<4)&(times<cut),
               returned=span(is_a[0,0],r,6,12).sum(1)>=5,
               kept_b=span(is_a[1,0],r,6,12).sum(1)<=1,
               avoided_c=span(is_a[2,0],r,6,12).sum(1)<=1)
    chain=np.ones(N,bool)
    rates={}
    for name,val in steps.items():
        chain &= val
        rates[name]=val.mean()
        rates['through_'+name]=chain.mean()
    gain=p['b16']-summary[4]['b16']
    recall=p['find4']-summary[5]['find4']
    tests=dict(stability=p['aaa']>=.85,shift=p['b_last']>=.70,benefit=gain>=.10,
               suppression=drop.mean()>=.20,causal=recall>=.20,return_a=p['old_a']>=.8,
               persist_b=p['old_b']<=.10,novel_c=p['old_c']<=.10,reopen=rise.mean()>=.20,
               joint=chain.mean()>=.50)
    line=dict(**key,archive=good.mean(),stable_gate=g_stable.mean(),b_gate=g_b.mean(),
              aba_gate=g_a.mean(),abb_gate=g_abb.mean(),abc_gate=g_c.mean(),
              gain=gain,drop=drop.mean(),recall=recall,rise=rise.mean(),
              abc_cost=summary[5]['c12']-p['c12'],abb_cost=summary[5]['b12']-p['b12'],
              vs_b39=p['b16']-summary[7]['b16'],vs_rotate=p['find4']-summary[6]['find4'],
              **rates,chain=chain.mean(),passed=int(all(tests.values())))
    criteria=dict(**key,**{'pass_'+k:int(v) for k,v in tests.items()})
    splits=[]
    for ok in (True,False):
        take=good==ok
        splits.append(dict(**key,correct=int(ok),n=take.sum(),find4=(take&(times<4)).sum(),
                           cut4=(take&(cut<4)).sum(),chain=(take&chain).sum()))
    curves=[]
    for anchor,start,scenes,left,right in [('s',s,[0,3,4],-3,18),('r',r,[0,1,2],-6,15)]:
        for k in scenes:
            for j in range(left,right):
                ix=(np.arange(N),start+j)
                curves.append(dict(**key,anchor=anchor,scene=SCENES[k],step=j,
                     gate=gate[k][ix].mean(),old=is_a[k,0][ix].mean(),correct=hit[k,0][ix].mean(),
                     cut_old=is_a[k,5][ix].mean(),full_old=is_a[k,4][ix].mean(),
                     weighted=(gate[k][ix]*d['memory'][np.arange(N),A]).mean()))
    return [line],[criteria],summary,splits,curves

def main():
    frames=[]
    for name,rows in zip(['lines','criteria','policies','initial','trajectory'],zip(*map(score,COHORT))):
        df=pd.DataFrame(sum(rows,[]))
        df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10f')
        frames.append(df)
    lines,tests,p,initial,traces=frames
    estimates=[]
    for group,df in lines.groupby('group'):
        arms=p[p.group==group].drop(columns='group').set_index(['seed','arm'])
        main=arms.xs('adaptive',level=1)
        samples={'lines':df.set_index('seed').drop(columns='group')}
        for arm in ARMS:
            v=arms.xs(arm,level=1)
            samples[arm]=v
            if arm!='adaptive':
                samples['adaptive-minus-'+arm]=main-v
        for arm,data in samples.items():
            for col in data:
                m=data[col].mean()
                width=student.ppf(.975,len(df)-1)*data[col].sem()
                if col=='passed':
                    z=1.95996398454
                    n=len(df)
                    center=(m+z*z/(2*n))/(1+z*z/n)
                    width=z*np.sqrt(m*(1-m)/n+z*z/(4*n*n))/(1+z*z/n)
                else:
                    center=m
                estimates.append(dict(group=group,arm=arm,metric=col,mean=m,
                                      low=center-width,high=center+width))
    pd.DataFrame(estimates).to_csv(OUT/'intervals.csv',index=False,float_format='%.10f')
    print(lines.groupby('group').passed.agg(['sum','size']))
    print(tests.drop(columns='seed').groupby('group').sum().T)
    print(lines.drop(columns='seed').groupby('group').mean().T.round(4))
    print(p[p.group=='16'].drop(columns=['group','seed']).groupby('arm').mean().T.round(4).to_string())
    print(initial.drop(columns='seed').groupby(['group','correct']).sum())

if __name__=='__main__':
    main()
