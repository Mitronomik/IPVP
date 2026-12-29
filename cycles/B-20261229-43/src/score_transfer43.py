"""Audit the second panel without altering B43 weights or decisions."""
from transfer43 import ROOT,read,restore,np,COHORT,NAMES,PRICE,BLOCKS,N,LABELS
from run43 import agent
from scipy.special import expit
from scipy.stats import binom,t as student
import pandas as pd

def optimal(k,n):
    # Flat prior over the two source mechanisms. Common fee .04 if following.
    q0,q1=.5144,.86
    posterior=lambda a,b:expit(a*np.log(q1/q0)+(b-a)*np.log((1-q1)/(1-q0)))
    weight=posterior(k,n)
    mean=q0+(q1-q0)*weight
    z=np.arange(25)
    mix=weight[:,None]*binom.pmf(z,24,q1)+(1-weight[:,None])*binom.pmf(z,24,q0)
    post=q0+(q1-q0)*posterior(k[:,None]+z,n+24)
    assert np.allclose((mix*post).sum(1),mean)
    price=(mix*np.maximum(post,.64)).sum(1)-np.maximum(mean,.64)
    ask=price>PRICE
    return ask,mean,post

def score(row):
    seed=row['seed']
    key=dict(group='pilot' if row['group']=='pilot' else row['origin'],seed=seed)
    h,d=read(ROOT/f'artifacts/source_{seed}.zip')
    _,params=read(ROOT/f'artifacts/experience_{seed}.zip')
    assert h['row']==row and h['order']==LABELS
    blocks=d['blocks'].astype(int)
    assert np.all(blocks.sum(2)==np.array(BLOCKS)[:,None])
    good=d['good']
    assert good.sum()==N//2
    p=np.where(good,.86,.5144)
    correct=blocks[:,:,0]+blocks[:,:,3]
    counts=correct[:4].cumsum(0)
    rows=[]
    def payoff(use,req,observed=False):
        if observed:
            return np.where(use,correct[5]/64-.04,blocks[5,:,2:].sum(1)/64)-PRICE*req
        return np.where(use,p-.04,.60)-PRICE*req
    for i,name in enumerate(NAMES):
        model,policy=restore(params,name)
        for j,label in enumerate(LABELS):
            base=j if j!=4 else 0
            n=192 if j==4 else int(label)
            k=counts[base]*(48 if j==4 else 1)
            sz=np.full(N,n)
            pre=agent.estimate(model,k,sz,bool(i))
            gain,_=agent.query(policy,k,sz,np.full(N,.64),np.full(N,PRICE),pre,bool(i))
            post=agent.estimate(model,k+correct[4],sz+24,bool(i))
            ask=gain>0
            updated=np.where(ask,post,pre)
            use=updated>=.64
            assert np.array_equal(d[name][j],np.column_stack([pre,gain,ask,updated,use]).astype('float32'))
            ref,mu,new=optimal(counts[base],[4,12,48,192][base])
            oracle_use=np.where(ref,new[np.arange(N),correct[4]],mu)>=.64
            for part,mask in [('all',np.ones(N,bool)),('three',counts[0]==3)]:
                avg=lambda x:np.asarray(x)[mask].mean()
                rows.append(dict(**key,model=name,n=label,subset=part,count=mask.sum(),
                    ask=avg(ask),wrong=use[mask&~good].mean(),reject=(~use[mask&good]).mean(),
                    expected=avg(payoff(use,ask)),never=avg(payoff(pre>=.64,False)),
                    always=avg(payoff(post>=.64,True)),oracle=avg(payoff(oracle_use,ref)),
                    oracle_ask=avg(ref),observed=avg(payoff(use,ask,True)),
                    obs_never=avg(payoff(pre>=.64,False,True)),obs_always=avg(payoff(post>=.64,True,True)),
                    mse=avg((updated-p)**2)))
        assert np.all(d[name][-1,counts[0]==3,:3]==d[name][-1,counts[0]==3,:3][0])
        real=counts[3]==144
        if real.any():
            assert np.all(d[name][3,real,:3]==d[name][-1,counts[0]==3,:3][0])
        if i:
            assert np.array_equal(d[name][0,:,:3],d[name][-1,:,:3])
    cases=rows[0:8:2]
    avg=lambda k:np.mean([x[k] for x in cases])
    gain=cases[0]['expected']-cases[0]['never']
    low=cases[3]['ask']<=.05
    dn=avg('expected')-avg('never')
    da=avg('expected')-avg('always')
    tests=dict(**key,small_gain=gain,vs_never=dn,vs_always=da,
        copy_loss=cases[0]['expected']-rows[8]['expected'],
        copy_loss3=rows[1]['expected']-rows[9]['expected'],real144=int((counts[3]==144).sum()),
        small=int(gain>=.005),large=int(low),both=int(min(dn,da)>0),
        passed=int(gain>=.005 and low and min(dn,da)>0))
    return rows,tests

if __name__=='__main__':
    records,checks=zip(*(score(row) for row in COHORT))
    df=pd.DataFrame(sum(records,[]))
    verdict=pd.DataFrame(checks)
    df.to_csv(ROOT/'results/source.csv',index=False,float_format='%.10f')
    verdict.to_csv(ROOT/'results/criteriaA.csv',index=False,float_format='%.10f')
    print(verdict.groupby('group')[['small','large','both','passed','real144']].sum())
    sub=df[(df.group=='16')&(df.model=='full')].drop(columns=['group','seed','model'])
    print(sub.groupby(['n','subset'],sort=False).mean().round(6).to_string())
    for col in ['small_gain','vs_never','vs_always','copy_loss','copy_loss3']:
        x=verdict[verdict.group=='16'][col]
        w=x.sem()*student.ppf(.975,len(x)-1)
        print(col,x.mean(),x.mean()-w,x.mean()+w)
