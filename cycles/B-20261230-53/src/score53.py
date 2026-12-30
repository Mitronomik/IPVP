"""Frozen evaluation. Conditional laws are never imported by the learner."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import betabinom,t as student
from run53 import ROOT,COHORT,SIZES,read,prior,a,ai,learn,digest
from run52 import generate,TEST,unpack,dictionary,NOVEL
from score52 import true_gain,rewards,PRICE,PRICES,panel,realized

DEST = ROOT/sys.argv[1] if sys.argv[1:] in (['A'],['B']) else ROOT
OUT = DEST/'results'


def expected(n,nets,g,gt,route,actions):
    ids,k = np.indices((3,n+1)).reshape(2,-1)
    tasks = a.Tasks(np.column_stack((np.full_like(k,n),k,*actions[:,ids])),nets[0],g)
    prob = betabinom.pmf(np.arange(33)[None,:],32,k[:,None]+1,n-k[:,None]+1)
    np.testing.assert_allclose(prob.sum(1),1.,atol=2e-12,rtol=0)
    actual = rewards(n,nets,g,gt)[2]+PRICE
    truth = np.where(ids==0,actual[k],0.)
    strategies = dict(reuse=(32,32,32),half=(16,16,0),loo=(31,1,0))
    if min(route[:2])>0:
        d,v,r = route
        strategies.update(discovered=route,forced=(d,v,min(d,v)))
    means = {key:np.sum(prob*tasks.value(32,*shape),axis=1).reshape(3,n+1)
             for key,shape in strategies.items()}
    return truth.reshape(3,n+1),means


def evaluate(row,tables):
    seed = int(row['seed'])
    ident = dict(panel=panel(row),seed=seed)
    nets,g,actions,prev,base = prior(seed)
    h,data = read(DEST/f'artifacts/roles_{seed}.zip')
    assert h['base']==base
    gt = true_gain(seed)
    masks = {}
    for m in SIZES:
        pair = data[f'mask_{m}']
        d,v,r = a.counts(pair)
        masks[m] = d,v,r
        tables['roles'].append(dict(**ident,m=m,decision=d,verification=v,shared=r,
                     unused=m-d-v+r,route=''.join('XDV*'[u+2*w] for u,w in pair.T.astype(int))))
    route = masks[32]
    err = {}
    agg = {}
    for n in NOVEL:
        ids,k,ans,fut = generate(seed,534,n,TEST)
        cell = dict(**ident,n=n)
        x = dictionary(n,nets,g,actions)
        truth,means = expected(n,nets,g,gt,route,actions)
        gross = x[ids,k,4]
        rank = np.argsort(np.argsort(-gross,axis=1,kind='stable'),axis=1)
        proposed = (rank<2)&(gross>PRICE)
        for tag,z in means.items():
            error = (z-truth)[ids,k][proposed]
            tables['bias'].append(dict(**cell,method=tag,proposed=error.size,
                    bias=error.mean(),mae=np.abs(error).mean()))
            err.setdefault(tag,[]).append(error)
        visible = (rank<2)&(gross>min(PRICES))
        sample = realized(n,nets,g,gt,actions,ids,k,ans,fut,visible)
        pred = {}
        for tag,rec,key in [('loo',prev,'learned'),('reuse',prev,'reuse'),('discovered',data,'gate')]:
            if key+'_validation' not in rec:
                continue
            if rec[key+'_validation'][-1]:
                model = unpack(rec,key)
                pred[tag] = learn.estimate(model,x.reshape(-1,5)).reshape(x.shape[:2])[ids,k]
            else:
                pred[tag] = gross
        for price in PRICES:
            base_mask = (rank<2)&(gross>price)
            choices = dict(parent=base_mask,**{tag:base_mask&(z>price) for tag,z in pred.items()})
            for tag,buy in choices.items():
                assert (buy.sum(1)<=2).all() and not (buy&~base_mask).any()
                gain = ((truth[ids,k]-price)*buy).sum(1).mean()
                realized_gain = ((sample-price)*buy).sum(1).mean()
                tables['test'].append(dict(**cell,price=price,method=tag,blocks=buy.sum(1).mean(),
                            gain=gain,observed=realized_gain,
                            tape=digest(ids,k,ans,fut).tobytes().hex(),
                            decisions=digest(np.packbits(buy)).tobytes().hex()))
                if price==PRICE:
                    agg.setdefault(tag,[]).append(gain)
    mae = {tag:np.abs(np.concatenate(arr)).mean() for tag,arr in err.items()}
    gain = {tag:np.mean(arr) for tag,arr in agg.items()}
    valid = not h['invalid']
    before,after,adopt = data['validation']
    nochange = np.array_equal(data['blind'],data['init'])
    separated = all(min(masks[m][:2])>0 and masks[m][2]==0 for m in (16,24,32))
    all_used = sum(route[:2])-route[2]==32
    flags = dict(detect=data['bias'][-1] and not data['fixed'][-1] and adopt and after<=.5*before,
                 separate=separated and all_used and nochange,
                 reduce=valid and mae['discovered']<=mae['reuse']/2 and mae['discovered']<mae['forced'],
                 deploy=valid and gain['discovered']>gain['reuse'] and
                        gain['discovered']>=.90*gain['loo'] and h['bits']==32 and
                        h['train']==98304 and h['valid']==49152)
    if DEST==ROOT/'A':
        flags['separation_a'] = bool(data['bias'][-1] and not data['fixed'][-1] and separated and nochange and adopt)
    tables['gates'].append(dict(**ident,**{k:int(v) for k,v in flags.items()},passed=int(all(flags.values()))))
    tables['lines'].append(dict(**ident,optimism=data['bias'][0],se=data['bias'][1],
            fixed=data['fixed'][0],fixed_se=data['fixed'][1],trigger=data['bias'][2],false_alarm=data['fixed'][2],
            adopt=adopt,before=before,after=after,reduction=1-after/before,null_same=int(nochange),
            deploy_gate=data.get('gate_validation',[np.nan])[-1],d=route[0],v=route[1],shared=route[2],
            **{'mae_'+k:v for k,v in mae.items()},**{'gain_'+k:v for k,v in gain.items()},
            rel=gain.get('discovered',np.nan)/gain['loo'],
            vs_reuse=gain.get('discovered',np.nan)-gain['reuse'],
            vs_loo=gain.get('discovered',np.nan)-gain['loo']))


def main():
    tables = {k:[] for k in ['roles','bias','test','gates','lines']}
    for row in COHORT:
        evaluate(row,tables)
    for name,rows in tables.items():
        df = pd.DataFrame(rows)
        if name=='test':
            df.to_csv(OUT/'test.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        else:
            df.to_csv(OUT/(name+'.csv'),index=False)
    ci = []
    for group,frame in pd.DataFrame(tables['lines']).groupby('panel'):
        for name,x in frame.drop(columns=['seed','panel']).items():
            x = x.dropna()
            if not len(x):
                continue
            avg = x.mean()
            w = x.sem()*student.ppf(.975,len(x)-1)
            ci.append(dict(panel=group,metric=name,n=len(x),mean=avg,lower=avg-w,upper=avg+w))
    pd.DataFrame(ci).to_csv(OUT/'intervals.csv',index=False)
    print(pd.DataFrame(tables['gates']).drop(columns='seed').groupby('panel').sum().to_string())


if __name__=='__main__':
    main()
