"""Read-only scoring, including exact integration over all 25 future counts."""
from run43 import ROOT,read,agent,restore,np,COHORT,NAMES,PRICES,SIZES,UNSEEN
import pandas as pd
from scipy.stats import betabinom,t as student
OUT=ROOT/'results'

def tabulate(net,blind):
    # Enumerate reliability estimates once per possible state, with no price input.
    table=np.zeros((281,281))
    n,k=np.tril_indices(281)
    valid=np.isin(n,[size+j for size in SIZES+UNSEEN for j in (0,24)])
    n,k=n[valid],k[valid]
    table[n,k]=agent.estimate(net,k,n,blind)
    return table

def panel(d,key,tag,name,table):
    k,n,p,b,extra,final=[d[tag+'_'+part] for part in ('k','n','p','b','extra','final')]
    record=d[tag+'_'+name][0]
    z=np.arange(25)
    weight=betabinom.pmf(z,24,k[:,None]+3,(n-k)[:,None]+1)
    assert np.allclose(weight.sum(1),1)
    mu=(k+3)/(n+4)
    posterior=(k[:,None]+3+z)/(n[:,None]+28)
    assert np.allclose((weight*posterior).sum(1),mu)
    sure=np.maximum(mu,b)
    ideal_info=(weight*np.maximum(posterior,b[:,None])).sum(1)
    voi=ideal_info-sure
    assert voi.min()>-1e-10
    pre=table[n,k]
    post=table[n[:,None]+24,k[:,None]+z]
    used=post>=b[:,None]
    before=np.where(pre>=b,mu,b)
    bought=(weight*np.where(used,posterior,b[:,None])).sum(1)
    # A shifted observation comes from a different case with the same n.
    shifted=np.arange(len(n))
    for size in np.unique(n):
        pos=np.flatnonzero(n==size)
        shifted[pos]=np.roll(pos,1)
    assert np.all(shifted!=np.arange(len(n))) and np.array_equal(n[shifted],n)
    unrelated=(weight[shifted]*np.where(used,mu[:,None],b[:,None])).sum(1)
    stats=[]
    masks=[]
    for i,c in enumerate(PRICES):
        ask=record[i,:,2].astype(bool)
        masks.append(ask)
        choose=record[i,:,4].astype(bool)
        updated=post[np.arange(len(n)),extra]
        assert np.allclose(record[i,:,0],pre)
        assert np.allclose(record[i,:,3],np.where(ask,updated,pre))
        assert np.array_equal(choose,np.where(ask,updated,pre)>=b)
        expect=np.where(ask,bought-c,before)
        always=bought-c
        small=np.where(n<=16,always,before)
        shuffled=np.where(ask,unrelated-c,before)
        optimal=np.maximum(sure,ideal_info-c)
        assert (expect<=optimal+1.e-10).all()
        def pay(choice,query):
            return np.where(choice,final/64,b)-c*query
        fields=dict(ask=ask,observations=24*ask,charge=c*ask,estimate=record[i,:,1],
            expected=expect,never=before,always=always,small=small,shuffled=shuffled,
            bayes=optimal,bayes_stop=sure,actual=pay(choose,ask),actual_stop=pay(pre>=b,False),
            actual_always=pay(updated>=b,True),
            actual_small=pay(np.where(n<=16,updated,pre)>=b,n<=16),
            actual_shuffle=pay(np.where(ask,post[np.arange(len(n)),extra[shifted]],pre)>=b,ask),
            mse_pre=(pre-p)**2,mse_post=(np.where(ask,updated,pre)-p)**2,
            mse_bought=ask*((pre-p)**2-(updated-p)**2),good=voi-c>=.01,bad=voi-c<=-.01)
        stats.append(fields)
    groups=[]
    for j,fields in enumerate([*stats,{f:np.concatenate([s[f] for s in stats]) for f in stats[0]}]):
        line=dict(**key,panel=tag,model=name,price=str(PRICES[j]) if j<2 else 'both')
        line.update({f:v.mean() for f,v in fields.items()})
        for mask in ['good','bad']:
            subset=fields[mask]
            line[mask+'_n']=int(subset.sum())
            line[mask+'_rate']=fields['ask'][subset].mean() if subset.any() else np.nan
        line['paid_n']=int(fields['ask'].sum())
        if line['paid_n']:
            line['mse_bought']=fields['mse_bought'].sum()/line['paid_n']
        else:
            line['mse_bought']=np.nan
        for base in ['never','always','small','shuffled','bayes_stop']:
            line['vs_'+base]=line['expected']-line[base]
        possible=line['bayes']-line['bayes_stop']
        line['fraction']=line['vs_bayes_stop']/possible if possible>1e-10 else np.nan
        groups.append(line)
    bysize=[]
    for size in np.unique(n):
        mask=n==size
        bysize.append(dict(**key,panel=tag,model=name,n=int(size),count=mask.sum(),
                           cheap=masks[0][mask].mean(),dear=masks[1][mask].mean(),
                           estimated=stats[0]['estimate'][mask].mean(),
                           optimal_rate=(voi[mask]>.015).mean()))
    return groups,bysize

def matched(d,key,name,table):
    rec=d['matched_'+name]
    rows=[]
    for size in (4,256):
        mask=d['matched_n']==size
        k=3*size//4
        p=d['matched_p'][mask]
        z=np.arange(25)
        prob=betabinom.pmf(z,24,k+3,size-k+1)
        post=(k+z+3)/(size+28)
        a=rec[0,0,mask,:]
        pre=a[0,0]
        assert np.all(a[:,:3]==a[0,:3])
        spent=a[0,2]
        stop=.75
        ask_value=prob@np.maximum(post,.75)-stop
        gain=(prob@np.where(table[size+24,k+z]>=.75,post,.75)-stop-.015)*spent
        before=((pre-p)**2).mean()
        after=((a[:,3]-p)**2).mean()
        row=dict(**key,model=name,n=size,prior=pre,estimate=a[0,1],oracle_gross=ask_value,
                 cheap=int(spent),dear=int(rec[0,1,mask,2][0]),
                 low=int(rec[1,0,mask,2][0]),high=int(rec[2,0,mask,2][0]),
                 after12=table[size+24,k+12],after23=table[size+24,k+23],
                 net_gain=gain,mse0=before,mse1=after,reduction=1-after/before)
        rows.append(row)
    return rows

def score(row):
    key=dict(group='pilot' if row['group']=='pilot' else row['origin'],seed=row['seed'])
    h,d=read(ROOT/('artifacts/experience_'+row['seed']+'.zip'))
    assert h['row']==row
    allrows,curves,pairs=[],[],[]
    for i,name in enumerate(NAMES):
        tab=tabulate(restore(d,name)[0],bool(i))
        pairs.extend(matched(d,key,name,tab))
        for tag in ('main','transfer'):
            results,trace=panel(d,key,tag,name,tab)
            allrows.extend(results)
            curves.extend(trace)
    x,y=pairs[:2]
    base=allrows[2]
    assert (base['model'],base['panel'],base['price'])==('full','main','both')
    tests=dict(small=x['cheap']==1,large=y['cheap']==0,price=x['dear']==0,
        context=x['low']==0 and x['high']==0,prior=max(abs(v['prior']-.75) for v in [x,y])<=.06,
        use=x['cheap'] and x['after12']<.75<=x['after23'],mse=x['reduction']>=.30,
        gain=x['net_gain']>=.015,never=base['vs_never']>0,always=base['vs_always']>0,
        rule=base['vs_small']>0,fraction=base['fraction']>=.40,
        worthwhile=base['good_rate']>=.70,waste=base['bad_rate']<=.15,
        error=base['mse_bought']>0,shuffle=base['vs_shuffled']>0)
    verdict=dict(**key,**{k:int(v) for k,v in tests.items()},passed=int(all(tests.values())))
    return allrows,curves,pairs,[verdict]

def main():
    sheets=[]
    for name,rows in zip(['policies','sizes','matched','criteria'],zip(*map(score,COHORT))):
        df=pd.DataFrame(sum(rows,[]))
        df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10f')
        sheets.append(df)
    data,sizes,pairs,tests=sheets
    intervals=[]
    for g,t in tests.groupby('group'):
        n=len(t)
        z=1.95996398454
        p=t.passed.mean()
        center=(p+z*z/(2*n))/(1+z*z/n)
        w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        intervals.append(dict(group=g,case='verdict',metric='passed',mean=p,low=center-w,high=center+w))
        samples={}
        for tag in ['main','transfer']:
            sub=data[(data.group==g)&(data.price=='both')&(data.panel==tag)]
            for m in NAMES:
                samples[tag+'_'+m]=sub[sub.model==m].set_index('seed').select_dtypes('number')
            samples[tag+'_contrast']=samples[tag+'_full']-samples[tag+'_blind']
        samples['matched']=pairs[(pairs.group==g)&(pairs.n==4)&(pairs.model=='full')].set_index('seed').select_dtypes('number')
        for label,sample in samples.items():
            for field in sample:
                x=sample[field]
                if x.isna().any():
                    continue
                m=x.mean()
                w=student.ppf(.975,n-1)*x.sem()
                intervals.append(dict(group=g,case=label,metric=field,mean=m,low=m-w,high=m+w))
    pd.DataFrame(intervals).to_csv(OUT/'intervals.csv',index=False,float_format='%.10f')
    print(tests.drop(columns='seed').groupby('group').sum().T)
    print(pairs[pairs.group=='16'].drop(columns=['group','seed']).groupby(['model','n']).mean().T.round(6))
    print(data[(data.group=='16')&(data.price=='both')].drop(columns=['group','seed','price']).groupby(['model','panel']).mean().T.round(6))
    print(sizes[(sizes.group=='16')&(sizes.model=='full')].groupby('n')[['cheap','dear','estimated','optimal_rate']].mean().round(5))

if __name__=='__main__':
    main()
