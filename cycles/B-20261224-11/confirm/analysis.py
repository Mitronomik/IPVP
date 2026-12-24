"""Apply the original criteria and assess the value scale independently of the policy."""
from repeat_cv import *
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'tests'))
import score,independent
score.seed=seed
score.ARMS=ARMS
def trajectory(g,rows,cal,bins):
    with zipfile.ZipFile(f'artifacts/learn_{g}.zip') as w,zipfile.ZipFile(f'artifacts/trial_{g}.zip') as z:
        code=get(z,'code')
        eta=get(z,'noise')*np.float32(3)
        x=stimuli(code,.20)
        for arm in ARMS:
            for step in (0,1200,2400):
                net=Agent(g)
                net.p={k:get(w,f'{arm}/{step}/'+k) for k in net.p}
                h=net.forward(x,eta)[1]
                logits,acts,_,_=branches(net,x,h)
                v=score.marginal(code%2,acts,logits,.2,None)
                if step==2400:
                    assert np.array_equal(acts,get(z,arm+'/actions')[2,2])
                    assert np.array_equal(logits,get(z,arm+'/logits')[2,2])
                rows.append(dict(seed=g,arm=arm,step=step,**{k:v[k] for k in ['groups','auc','check','baseline','accuracy','net','gain_random']}))
                if arm!='V' or step!=2400:continue
                raw=logits[:,:2].max(1).astype(float)
                prob=raw.clip(0,1)
                ok=(acts[1]==code%2).astype(float)
                paid=acts[0]==2
                idx=np.minimum((10*prob).astype(int),9)
                ece=0.
                def mean(a,m):return a[m].mean() if m.any() else None
                for j in range(10):
                    m=idx==j
                    ece+=abs((ok[m]-prob[m]).sum())/N
                    bins.append(dict(seed=g,bin=j,n=int(m.sum()),estimate=mean(prob,m),actual=mean(ok,m)))
                brier=((prob-ok)**2).mean()
                const=((ok-ok.mean())**2).mean()
                cal.append(dict(seed=g,arm=arm,estimate=prob.mean(),actual=ok.mean(),
                    outside=(prob!=raw).mean(),brier=brier,constant=const,improvement=const-brier,ece=ece,
                    if_paid=mean(ok,paid),if_refused=mean(ok,~paid),pred_paid=mean(prob,paid),pred_refused=mean(prob,~paid)))
def run():
    grid=[];criteria=[];progress=[];examples=[];points=[];cal=[];bins=[];pairs=[]
    for i in range(16):
        score.analyze(i,grid,criteria,progress,examples)
        g=seed(i)
        trajectory(g,points,cal,bins)
        m={r['arm']:r for r in criteria if r['seed']==g}
        pairs.append(dict(seed=g,contrast='V-C',**{k:m['V'][k]-m['C'][k]
            if m['V'][k] is not None and m['C'][k] is not None else None
            for k in ['net','baseline','accuracy','check','cost','lift','auc','gain_random','decrease']}))
    for fn,data,keys in [('grid',grid,['arm','sigma','fee']),('criteria',criteria,['arm']),
                         ('paired',pairs,['contrast']),('trajectory',points,['arm','step']),
                         ('calibration',cal,['arm']),('learning',progress,['arm','through'])]:
        score.csvfile(f'results/{fn}.csv',data)
        score.csvfile(f'results/{fn}-summary.csv',score.summarize(data,keys))
    score.csvfile('results/example.csv',examples)
    score.csvfile('results/bins.csv',bins)
    report={}
    for arm in ARMS:
        report[arm]={k:score.wilson(sum(x[k] for x in criteria if x['arm']==arm),16) for k in ['R','S','G','joint']}
    report['net_difference']=score.interval([x['net'] for x in pairs])
    report['brier_improvement']=score.interval([x['improvement'] for x in cal])
    report['pass']=bool(report['V']['joint']['count']>=12 and report['net_difference']['low']>0)
    report['brier_pass']=bool(report['brier_improvement']['low']>0)
    Path('results/decision.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)
    rows={(r['seed'],r['arm']):r for r in criteria}
    for i in range(16):independent.verify(seed(i),rows)
if __name__=='__main__':run()
