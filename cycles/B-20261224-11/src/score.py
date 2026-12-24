"""One statistical unit per seed. All forecasts within an item differ only by internal noise."""
from task import *
import csv
from scipy.special import expit
from scipy.stats import norm,t,rankdata
def csvfile(path,rows):
    with open(path,'w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader();out.writerows(rows)
def interval(vals):
    v=np.asarray(vals,float);n=len(v)
    if n==0:return dict(n=0,mean=None,low=None,high=None,minimum=None,maximum=None)
    h=t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n) if n>1 else None
    return dict(n=n,mean=v.mean(),low=v.mean()-h if n>1 else None,high=v.mean()+h if n>1 else None,
                minimum=v.min(),maximum=v.max())
def summarize(rows,keys):
    out=[]
    for group in dict.fromkeys(tuple(x[k] for k in keys) for x in rows):
        sub=[x for x in rows if tuple(x[k] for k in keys)==group]
        assert len(sub) in (5,16)
        for k in sub[0]:
            if k not in keys+['seed']:
                out.append(dict(**dict(zip(keys,group)),metric=k,**interval([x[k] for x in sub if x[k] is not None])))
    return out
def wilson(passed,n):
    p=passed/n;z=norm.ppf(.975)
    mid=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(count=int(passed),n=n,low=max(0.,mid-rad),high=min(1.,mid+rad))

def paired(error,check,strength):
    e=error.reshape(64,32);q=check.reshape(64,32)
    n=e.sum(1);m=32-n;pairs=n*m
    # Rank the error above a correct answer if its direct-action margin is smaller.
    ranks=rankdata(-strength.reshape(64,32),axis=1)
    win=(ranks*e).sum(1)-n*(n+1)/2
    er=((e&q).sum(1)*m).sum()
    cor=((~e&q).sum(1)*n).sum()
    total=pairs.sum()
    return dict(groups=int((pairs>0).sum()),comparisons=int(total),
        auc=win.sum()/total if total else None,paid_err=er/total if total else None,
        paid_ok=cor/total if total else None,lift=(er-cor)/total if total else None)

def marginal(y,acts,logits,fee,ideal):
    act,direct,fresh,fake=acts
    q=act==2
    assert np.array_equal(direct,logits[:,:2].argmax(1)) and np.array_equal(act,logits.argmax(1))
    e=direct!=y;right=fresh==y
    strength=np.abs(logits[:,0].astype(float)-logits[:,1])
    out=paired(e,q,strength)
    move=(q.astype(float).reshape(64,32).mean(1)).repeat(32)
    shift=np.roll(q.reshape(64,32),1,axis=1).ravel()
    def utility(use):return ((~e)*(1.-use)+(right.astype(float)-fee)*use).mean()
    score=utility(q)
    out.update(check=q.mean(),cost=fee*q.mean(),baseline=(~e).mean(),
       forced=right.mean(),accuracy=np.where(q,right,~e).mean(),net=score,
       never=utility(np.zeros_like(q)),always=utility(np.ones_like(q)),permuted=utility(move),
       rotated=utility(shift),gain_never=score-utility(np.zeros_like(q)),gain_always=score-utility(np.ones_like(q)),
       gain_random=score-utility(move),gain_rotation=score-utility(shift),
       false_read=np.where(q,fake==y,~e).mean(),forced_false=(fake==y).mean(),
       errors=int(e.sum()),payments=int(q.sum()),corrected=int((q&e&right).sum()),
       spoiled=int((q&~e&~right).sum()),ideal=ideal)
    return out

def analyze(i,grid,criteria,progress,examples):
    g=seed(i)
    with zipfile.ZipFile(f'artifacts/trial_{g}.zip') as z,zipfile.ZipFile(f'artifacts/learn_{g}.zip') as w:
        y=get(z,'code')%2;noise=get(z,'noise').astype(float)
        packed=get(w,'actions');pay=get(w,'terminal')/20.
        for k,arm in enumerate(ARMS):
            direct_guesses=packed[k]//4
            for j in range(0,STEPS,200):
                sl=slice(j,j+200)
                progress.append(dict(seed=g,arm=arm,through=j+200,score=pay[k,sl].mean(),
                    readings=(packed[k,sl]%4==2).mean(),correct=(direct_guesses[sl]==get(w,'stimuli')[sl]%2).mean()))
            clean=get(z,arm+'/clean').astype(float)
            mu0=clean[0];mu1=clean[32]
            assert np.array_equal(clean,np.where(y[:,None]==1,mu1,mu0))
            acts=get(z,arm+'/actions')
            logits=get(z,arm+'/logits')
            balance=get(z,arm+'/balance')
            m={}
            for s,sigma in enumerate(SIGMA):
                if sigma>0:
                    noisy=clean+noise*sigma
                    odds=(((noisy-mu0)**2).sum(1)-((noisy-mu1)**2).sum(1))/(2*sigma**2)
                    certainty=expit(abs(odds))
                else:certainty=np.ones(N)
                for j,fee in enumerate(PRICE):
                    ideal=np.maximum(certainty,1-fee).mean()
                    v=m[s,j]=marginal(y,acts[s,j],logits[s,j],fee,ideal)
                    assert abs(v['net']-balance[s,j].mean()/1000)<1e-8
                    grid.append(dict(seed=g,arm=arm,sigma=sigma,fee=fee,**v))
            r=m[2,2]
            slope=m[2,0]['check']-m[2,5]['check']
            R=r['groups']>=32 and r['auc'] is not None and r['auc']>=.65
            S=.05<=r['check']<=.95 and r['lift'] is not None and r['lift']>=.20 and slope>=.20 and r['forced']>=.90
            G=min(r['gain_never'],r['gain_always'],r['gain_random'])>=.01 and min(m[2,1]['gain_random'],m[2,3]['gain_random'])>1e-12
            criteria.append(dict(seed=g,arm=arm,**r,cheap=m[2,0]['check'],expensive=m[2,5]['check'],decrease=slope,
                gain_125=m[2,1]['gain_random'],gain_300=m[2,3]['gain_random'],
                R=int(R),S=int(S),G=int(G),joint=int(R and S and G)))
            if i in (0,5):
                for a in range(32):
                    x=acts[2,2,:,a]
                    examples.append(dict(seed=g,arm=arm,group=0,repeat=a,truth=y[a],direct=x[1],action=x[0],
                        after_read=x[2],after_lie=x[3],balance=balance[2,2,a]/1000,
                        margin=abs(logits[2,2,a,0]-logits[2,2,a,1])))
def compute(group,dest=Path('results')):
    assert group in ('main','pilot')
    ids=range(5) if group=='pilot' else range(5,21)
    grid=[];criteria=[];progress=[];examples=[]
    for i in ids:analyze(i,grid,criteria,progress,examples)
    pairs=[]
    for g in sorted(set(r['seed'] for r in criteria)):
        x={r['arm']:r for r in criteria if r['seed']==g}
        for a,b in [('C','P'),('C','F')]:
            pairs.append(dict(seed=g,contrast=a+'-'+b,**{k:x[a][k]-x[b][k]
                if x[a][k] is not None and x[b][k] is not None else None
                for k in ('net','baseline','auc','check','lift','gain_random','decrease')}))
    for fn,data,keys in [('grid',grid,['arm','sigma','fee']),('criteria',criteria,['arm']),('paired',pairs,['contrast'])]:
        csvfile(dest/f'{group}-{fn}.csv',data)
        csvfile(dest/f'{group}-{fn}-summary.csv',summarize(data,keys))
    csvfile(dest/f'{group}-example.csv',examples)
    csvfile(dest/f'{group}-learning.csv',progress)
    summary={}
    for arm in ARMS:
        summary[arm]={k:wilson(sum(x[k] for x in criteria if x['arm']==arm),len(ids)) for k in ['R','S','G','joint']}
    summary['pass']=summary['C']['joint']['count']>=12 if group=='main' else None
    (dest/f'{group}-decision.json').write_text(json.dumps(summary,indent=2)+'\n')
    print({k:{v:d['count'] for v,d in summary[k].items()} for k in ARMS})
if __name__=='__main__':compute(sys.argv[1])
