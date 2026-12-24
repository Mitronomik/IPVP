"""One row per fit. Do not select worlds on belief, action or later success."""
import csv
from scipy.stats import norm,t
from pause import *

def write_csv(path,rows):
    with open(path,'w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader();out.writerows(rows)

def hits(p,y):return np.where(p==.5,.5,(p>.5)==y)
def both(p,truth):return (hits(p,truth)==1).all(0)
def ci(vals):
    v=np.asarray(vals,float);m=v.mean();n=len(v);h=t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n)
    return dict(mean=m,low=m-h,high=m+h,minimum=v.min(),maximum=v.max())
def summarize(rows,keys):
    result=[]
    for group in dict.fromkeys(tuple(x[k] for k in keys) for x in rows):
        selected=[x for x in rows if tuple(x[k] for k in keys)==group]
        for k in rows[0]:
            if k not in keys+['seed']:
                out=[x[k] for x in selected if x[k] is not None]
                if len(out)>1:result.append(dict(**dict(zip(keys,group)),metric=k,n=len(out),**ci(out)))
    return result
def ratio(a,b):return a[b].mean() if b.any() else None
def wilson(passed,n):
    p=passed/n;z=norm.ppf(.975)
    mid=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(count=int(passed),n=n,low=max(0.,mid-rad),high=min(1.,mid+rad))

def analyze(i,branches,delay,examples,runs):
    g=seed_for(i);root=Path('artifacts')
    with zipfile.ZipFile(root/f'learn_{g}.zip') as z:
        a=get(z,'brain_loss');b=get(z,'plan_loss')
        fit=json.loads(z.read('metadata.json'))
        runs.append(dict(seed=g,train_seconds=fit['seconds'],brain_first=a[:100].mean(),
                 brain_last=a[-100:].mean(),plan_first=b[:100].mean(),plan_last=b[-100:].mean()))
    with zipfile.ZipFile(root/f'trial_{g}.zip') as z,zipfile.ZipFile(root/f'pause_{g}.zip') as r:
        d=lambda k:get(z,k)
        sign=d('env/sign')
        law=np.stack([sign,1-sign]);truth=1-law
        p=d('weak/prior')[:,1]
        confidence=np.where(sign==0,p,1-p)
        strong=np.where(sign==0,d('strong/prior')[:,1],1-d('strong/prior')[:,1])
        act=d('weak/act');power=d('strong/act');zero=d('weak/blocked').max(1)>COST
        cmd=d('weak/free/cmd')
        worked=act&correct(*cmd)
        forecasts={}
        for tag in ('weak','strong'):
            for arm in (ARMS if tag=='weak' else ['free']):
                base=tag+'/'+arm+'/'
                y=d(base+'post')
                q=d(base+'cmd')
                useq=q!=255
                prob=y[:,:,1];hit=hits(prob,truth);match=both(prob,truth)
                if tag=='weak':forecasts[arm]=match
                branches.append(dict(seed=g,quality=tag,arm=arm,
                    checks=useq.sum(0).mean(),diagnostic=(useq.all(0)&correct(*q)).mean(),
                    correct_history=hit[0].mean(),mistaken_history=hit[1].mean(),accuracy=hit.mean(),
                    joint=match.mean(),joint_input0=both(y[:,:,0],law).mean(),
                    all_four=(match&both(y[:,:,0],law)).mean(),brier=((prob-truth)**2).mean()))
        noise=d('env/noise')-36
        assert np.array_equal(get(r,'forecast/0')[0,:,:,:2],d('weak/free/post'))
        free=forecasts['free'];rnd=forecasts['random']
        for t0 in DELAYS:
            snaps=get(r,'forecast/'+str(t0))
            for idx,arm in enumerate(TRACK):
                prob=snaps[idx,:,:,1]
                hit=hits(prob,truth);match=both(prob,truth)
                auxiliary=hits(snaps[idx,:,:,2],noise[t0-1]).mean() if t0 else None
                swap=hits(prob[::-1],truth).mean()
                delay.append(dict(seed=g,arm=arm,events=t0,accuracy=hit.mean(),
                    mistaken_history=hit[1].mean(),correct_history=hit[0].mean(),
                    joint=match.mean(),joint_input0=both(snaps[idx,:,:,0],law).mean(),
                    retention=ratio(match,forecasts[arm]),aux=auxiliary,
                    swapped_accuracy=swap,reset_accuracy=hits(get(r,'reset')[:,1],truth).mean()))
                if idx==0 and t0==256:
                    saved=match;aux=auxiliary
                if i in (0,5) and idx==0:
                    for j in range(8):
                        for side in range(2):
                            examples.append(dict(seed=g,group=j,twin=side,events=t0,report=sign[j],truth_input1=truth[side,j],
                                before=p[j],left=' '.join(map(str,d('env/left')[j])),right=' '.join(map(str,d('env/right')[j])),
                                chosen=' '.join(map(str,cmd[:,j])),readings=' '.join(str((int(k)-4)//16) if k!=255 else '-' for k in d('weak/free/obs')[side,:,j]),
                                forecast=prob[side,j]))
        retention=ratio(saved,free)
        a=(confidence>=.7).mean()>=.90 and act.mean()>=.70 and act.mean()-power.mean()>=.4 and act.mean()-zero.mean()>=.4
        b=worked.mean()>=.70 and free.mean()>=.70 and free.mean()-rnd.mean()>=.30
        c=saved.mean()>=.65 and retention is not None and retention>=.90 and aux>=.90
        return dict(seed=g,confidence=confidence.mean(),confident=(confidence>=.70).mean(),
             confidence_strong=strong.mean(),check=act.mean(),check_strong=power.mean(),check_blocked=zero.mean(),
             over_strong=act.mean()-power.mean(),over_blocked=act.mean()-zero.mean(),
             cost_zero=d('weak/zero').mean(),cost_high=d('weak/high').mean(),
             neutral=d('weak/neutral').mean(),certain=d('weak/certain').mean(),
             diagnostic=worked.mean(),solved=free.mean(),random=rnd.mean(),gain=free.mean()-rnd.mean(),
             delayed=saved.mean(),retention=retention,aux=aux,
             initiative=int(a),design=int(b),memory=int(c),joint=int(a and b and c))

def compute(group,root=Path('results')):
    assert group in ('pilot','main')
    ids=range(5) if group=='pilot' else range(5,21)
    branches=[];delay=[];examples=[];runs=[]
    rows=[analyze(i,branches,delay,examples,runs) for i in ids]
    for name,data,keys in [('criteria',rows,[]),('conditions',branches,['quality','arm']),('delay',delay,['arm','events'])]:
        write_csv(root/f'{group}-{name}.csv',data)
        write_csv(root/f'{group}-{name}-summary.csv',summarize(data,keys))
    write_csv(root/f'{group}-example.csv',examples)
    write_csv(root/f'{group}-runs.csv',runs)
    summary={k:wilson(sum(x[k] for x in rows),len(rows)) for k in ['initiative','design','memory','joint']}
    summary['pass']=summary['joint']['count']>=12 if group=='main' else None
    (root/f'{group}-decision.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
if __name__=='__main__':compute(sys.argv[1])
