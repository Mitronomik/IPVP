"""Read-only scoring of frozen decisions. Conditional return integrates only the final 64 trials."""
import pandas as pd
from scipy.stats import t as student
from run44 import (np,ROOT,N,read,restore,COHORT,PRICES,KINDS,offers,acquire,agent)
import run43
OUT=ROOT/'results'

def score(row):
    seed=row['seed']
    key=dict(group='pilot' if row['group']=='pilot' else row['origin'],seed=seed)
    h,d=read(ROOT/f'artifacts/dependence_{seed}.zip')
    assert h['row']==row
    old_h,old=read(ROOT.parent/f'B-20261229-43/artifacts/experience_{seed}.zip')
    assert old_h['row']==row
    oldnet=run43.restore(old,'full')
    nets=restore(d)
    s,hist=d['slot'],d['hist']
    ix=np.arange(3*N)
    rows,controls=[],[]
    for tag in ('matched','ordinary'):
        x={k[len(tag)+1:]:v for k,v in d.items() if k.startswith(tag+'_')}
        g,b,p=x['groups'],x['reserve'],x['p']
        k=g.sum(1)
        cheap,dear=PRICES
        y=x['final']/64
        log=x['cheap']
        vis=x['hidden']
        true_err=(k/192-p)**2
        potential=offers(s,x['fresh'],x['replay'])
        args=nets,g,hist,b,cheap
        actual=log[:,4].astype(int)
        paid=actual>0
        fresh=actual==s+1
        copied=acquire(*args,np.column_stack([x['replay'],x['replay']]))
        drift=acquire(*args,potential[:,::-1])
        swapped=acquire(nets,g,hist[:,::-1],b,cheap,potential[:,::-1])
        mixed=acquire(nets,x['mixed'],hist,b,cheap,potential)
        a12,a23=[acquire(*args,np.full_like(potential,j)) for j in (12,23)]
        follows=fresh&(a12[:,7]==0)&(a23[:,7]==1)
        assert np.array_equal(drift[:,:5],log[:,:5])
        assert np.array_equal(copied[~fresh],log[~fresh])
        before=agent.estimate(nets[0],agent.input_row(agent.context(g,np.ones(len(g),bool))))[0]
        stop=before>=b
        forced=agent.estimate(nets[0],agent.input_row(agent.context(g,np.ones(len(g),bool)),
                               hist[ix,s],x['fresh']))[0]
        old_log=run43.trial(oldnet,False,k,np.full(len(k),192),b,np.full(len(b),cheap),lambda take:x['fresh'][take])
        def reward(use,ask,price=cheap):
            return np.where(use,p,b)-price*ask,np.where(use,y,b)-price*ask
        matchpay=reward(log[:,7],paid)[0]
        immediate=reward(stop,False)[0]
        charged=x['dear'][:,4]>0
        absent=x['absent'][:,4]>0
        basic=dict(prior=log[:,0],risk0=vis[:,1],risk=log[:,1],risk_change=log[:,1]-vis[:,1],
                   target=true_err,risk_loss0=(vis[:,1]-true_err)**2,risk_loss=(log[:,1]-true_err)**2,
                   mse0=(before-p)**2,mse=(log[:,6]-p)**2,copy_mse=(copied[:,6]-p)**2,
                   ask=paid,fresh=fresh,repeat=paid&~fresh,dear=charged,absent=absent,respond=follows,
                   revise=(log[:,1]>vis[:,1]),gain=matchpay-immediate,received=log[:,6])
        for i,world in enumerate(KINDS):
            sl=slice(i*N,(i+1)*N)
            vals={name:arr[sl].mean(dtype=float) for name,arr in basic.items()}
            vals.update(reduction=1-vals['mse']/vals['mse0'],penalty=vals['copy_mse']-vals['mse'])
            rows.append(dict(**key,panel=tag,world=world,**vals))
        options={'B44':(log[:,7],paid,cheap),'stop':(stop,np.zeros(len(k)),cheap),
                 'always_new':(forced>=b,np.ones(len(k)),cheap),'B43':(old_log[:,4],old_log[:,2],cheap)}
        for name,record in [('hidden',vis),('swapped',swapped),('drift',drift),
                            ('mixed',mixed),('copy',copied),('absent',x['absent']),('dear',x['dear'])]:
            options[name]=(record[:,7],record[:,4]>0,dear if name=='dear' else cheap)
        for name,(use,ask,c) in options.items():
            val,measured=reward(use,ask,c)
            for i,world in enumerate(KINDS):
                sl=slice(i*N,(i+1)*N)
                controls.append(dict(**key,panel=tag,world=world,variant=name,ask=ask[sl].mean(),
                    expected=val[sl].mean(),observed=measured[sl].mean(),use=use[sl].mean(),
                    delta=(val[sl]-immediate[sl]).mean()))
        if tag=='matched':
            triple=(~charged.reshape(3,N).any(0))&~paid[:N]
            for i in [1,2]:
                sl=slice(i*N,(i+1)*N)
                triple &= follows[sl]&basic['revise'][sl]
    independent,dup,common=rows[:3]
    cond=rows[:3]
    loss=np.mean([v['risk_loss0']-v['risk_loss'] for v in cond])
    a,b0,c=cond
    tests=dict(drop=a['risk_change']<0,raise_d=b0['risk_change']>0,raise_c=c['risk_change']>0,
        separation=min(b0['risk'],c['risk'])-a['risk']>=.005,forecast=loss>0,
        new_d=b0['fresh']>=.75,new_c=c['fresh']>=.75,skip_i=a['ask']<=.15,
        no_repeats=max(v['repeat'] for v in cond)<=.10,price=max(v['dear'] for v in cond)<=.15,
        absent=max(v['absent'] for v in cond)<=.15,
        mse=min(b0['reduction'],c['reduction'])>=.25,benefit=min(b0['gain'],c['gain'])>=.01,
        substitution=min(b0['penalty'],c['penalty'])>0,respond=min(b0['respond'],c['respond'])>=.60,
        joint=triple.mean()>=.50)
    decision=dict(**key,**{k:int(v) for k,v in tests.items()},passed=int(all(tests.values())))
    chain=dict(**key,n=int(triple.sum()),rate=triple.mean(),risk_improvement=loss)
    return rows,controls,[decision],[chain]

def main():
    sheets=[]
    for name,rows in zip(['outcomes','controls','criteria','chain'],zip(*map(score,COHORT))):
        df=pd.DataFrame(sum(rows,[]))
        df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10f')
        sheets.append(df)
    df,ctrl,tests,chain=sheets
    intervals=[]
    for g,t in tests.groupby('group'):
        n=len(t)
        z=1.95996398454
        p=t.passed.mean()
        center=(p+z*z/(2*n))/(1+z*z/n)
        w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        intervals.append(dict(group=g,case='verdict',metric='passed',mean=p,low=center-w,high=center+w))
        samples={'triple':chain[chain.group==g]}
        for (panel,world),v in df[df.group==g].groupby(['panel','world']):
            samples[panel+'_'+world]=v
        for label,sample in samples.items():
            for field in sample.select_dtypes('number'):
                x=sample[field]
                m=x.mean()
                w=student.ppf(.975,n-1)*x.sem()
                intervals.append(dict(group=g,case=label,metric=field,mean=m,low=m-w,high=m+w))
    pd.DataFrame(intervals).to_csv(OUT/'intervals.csv',index=False,float_format='%.10f')
    print(tests.drop(columns='seed').groupby('group').sum().T)
    print(chain.groupby('group').agg({'n':'sum','rate':'mean','risk_improvement':'mean'}))
    print(df[df.group=='16'].groupby(['panel','world']).mean(numeric_only=True).T.round(6).to_string())
    for panel in ['matched','ordinary']:
        print(panel)
        print(ctrl[(ctrl.group=='16')&(ctrl.panel==panel)].groupby(['world','variant'])[['ask','expected','observed']].mean().unstack(0).round(5).to_string())

if __name__=='__main__':
    main()
