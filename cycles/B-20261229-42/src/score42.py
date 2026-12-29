"""Prespecified scoring. No model fits. Action 0 commits, 1/2 pay once."""
from run42 import ROOT,read,COHORT,REGIMES,COSTS,N,np
import pandas as pd
from scipy.stats import t as student
OUT=ROOT/'results'

def score(row):
    ids=dict(group='pilot' if row['group']=='pilot' else row['origin'],seed=row['seed'])
    h,d=read(ROOT/('artifacts/confirm_'+row['seed']+'.zip'))
    assert h['row']==row
    ok=d['first']>=0
    n=int(ok.sum())
    ix=np.arange(n)
    slot=d['slot'][ok].astype(int)
    inv=d['invert'][ok]
    tab,counts=[],[]
    const=np.mean([r for r,_ in REGIMES[:3]])
    for k,(r,none) in enumerate(REGIMES):
        true=d['state'][k,ok]
        bits=d['bits'][k,ok]
        prior=d['prior'][k]
        now=(prior>=.5)==true
        cf=d['cf'][k]>=.5
        pred=cf[slot,bits[ix,slot],ix]
        echo=cf[1-slot,bits[ix,1-slot],ix]
        for j,c in enumerate(COSTS):
            action=d['action'][k,j]
            final=d['after'][k,j]>=.5
            bought=action>0
            use=(action==slot+1)&(not none)
            hit=final==true
            follow=use&cf[slot,(~inv).astype(int),ix]&~cf[slot,inv.astype(int),ix]
            gain=hit.astype(float)-c*bought
            swap=d['swap_action'][k,j]
            shuffled=d['null_action'][k,j]
            # Exchange the live roles without changing any history or purchased port.
            # The same replacement is also a replay of the unchosen answer.
            switched=np.where(bought,cf[action-1,bits[ix,2-action.clip(1,2)],ix],final)
            copy=np.where(use,cf[slot,bits[ix,1-slot],ix],final)
            one=dict(**ids,regime=k,price=c,rel=r,available=int(not none),
                estimate=prior.mean(),actual=true.mean(),
                brier=np.mean((prior-true)**2),constant=np.mean((const-true)**2),
                buy=bought.mean(),use=use.mean(),echo=(bought&~use).mean(),
                direct=use[~inv].mean(),inverted=use[inv].mean(),
                follow=follow.mean(),right=hit.mean(),net=gain.mean(),
                skip=now.mean(),delta=(gain-now).mean(),
                random=.5*((pred==true).mean()+(echo==true).mean())-c,
                oracle=max(r,.86-c) if not none else r,
                swap_use=((swap==2-slot)&(not none)).mean(),
                swapped=((d['swap_after'][k,j]>=.5)==true).mean(),
                shuffled_buy=(shuffled>0).mean(),
                shuffled_use=((shuffled==slot+1)&(not none)).mean(),
                copy_acc=(copy==true).mean(),drift_acc=(switched==true).mean(),
                swap_equiv=(swap==np.where(bought,3-action,0)).mean())
            if not none:
                one.update(always=(pred==true).mean()-c,
                           ind_one=bits[ix,slot].mean(),echo_one=bits[ix,1-slot].mean())
            tab.append(one)
            counts.append(dict(**ids,regime=k,price=c,n=n,positive=int(true.sum()),
                 negative=int((~true).sum()),rescued=int((~true&~final).sum()),
                 lost=int((true&~final).sum()),paid=int(bought.sum()),
                 useful=int(use.sum()),follow=int(follow.sum()),right=int(hit.sum()),
                 drift_right=int((switched==true).sum())))
            if k==0 and j==0:
                chain=follow&hit
    chain &= (d['action'][0,1]==0)&(d['action'][2,0]==0)
    weak,high,mid,_,strong,_,both,_=tab
    avg={field:np.mean([z[field] for z in tab[:6]]) for field in
         ['net','skip','random','always','oracle','brier','constant','right','buy']}
    diff=strong['estimate']-weak['estimate']
    line=dict(**ids,n=n,coverage=n/N,joint_n=chain.sum(),joint=chain.sum()/N,
              spread=diff,**avg,vs_skip=avg['net']-avg['skip'],
              vs_random=avg['net']-avg['random'],vs_always=avg['net']-avg['always'],
              gap=avg['oracle']-avg['net'],brier_gain=avg['constant']-avg['brier'])
    checks=dict(reach=n/N>=.8,
          calibration=all(abs(z['estimate']-z['rel'])<=.07 for z in [weak,mid,strong]),
          spread=diff>=.25,brier=line['brier_gain']>0,independent=weak['use']>=.80,
          both_codes=min(weak['direct'],weak['inverted'])>=.70,echo=weak['echo']<=.10,
          strong=strong['buy']<=.15,expensive=high['buy']<=.15,absent=both['buy']<=.15,
          benefit=weak['delta']>=.10,follow=weak['follow']>=.70,
          better_stop=line['vs_skip']>0,better_random=line['vs_random']>0,
          chain=line['joint']>=.55)
    return [line],[dict(**ids,**{k:int(v) for k,v in checks.items()},passed=int(all(checks.values())))],tab,counts

def main():
    sheets=[]
    for name,rows in zip(['lines','criteria','scenarios','counts'],zip(*map(score,COHORT))):
        df=pd.DataFrame(sum(rows,[]))
        df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10f')
        sheets.append(df)
    lines,tests,cases,counts=sheets
    intervals=[]
    for group,df in lines.groupby('group'):
        n=len(df)
        z=1.95996398454
        p=tests[tests.group==group].passed.mean()
        center=(p+z*z/(2*n))/(1+z*z/n)
        w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        intervals.append(dict(group=group,case='overall',metric='passed',mean=p,low=center-w,high=center+w))
        samples={'overall':df}
        for (k,c),v in cases[cases.group==group].groupby(['regime','price']):
            samples[f'{k}/{c}']=v
        for label,sample in samples.items():
            for field in sample.columns.difference(['group','seed','regime','price','available','rel']):
                x=sample[field]
                if x.isna().all():
                    continue
                m=x.mean()
                w=student.ppf(.975,n-1)*x.sem()
                intervals.append(dict(group=group,case=label,metric=field,mean=m,low=m-w,high=m+w))
    pd.DataFrame(intervals).to_csv(OUT/'intervals.csv',index=False,float_format='%.10f')
    print(tests.drop(columns='seed').groupby('group').sum().T)
    print(lines.drop(columns='seed').groupby('group').mean().T.round(5))
    print(cases[cases.group=='16'].drop(columns=['group','seed']).groupby(['regime','price']).mean().T.round(4).to_string())
    print(counts[counts.group=='16'].drop(columns=['group','seed']).groupby(['regime','price']).sum().to_string())

if __name__=='__main__':
    main()
