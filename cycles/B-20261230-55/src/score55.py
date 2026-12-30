"""Frozen external evaluator. Access to overlap and exact value is confined here."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import t as student,betabinom
from run55 import ROOT,B54,B53,COHORT,read,digest,prior,a,mon
from run52 import generate,unpack,dictionary,NOVEL,KNOWN,learn
from score52 import true_gain,rewards,PRICE,PRICES,panel,realized

OUT = ROOT/'results'
SIZE = 8192
TOL = 1.e-12


def sources(seed,out):
    _,par = read(B54/f'artifacts/goal_{seed}.zip')
    _,old = read(B53/f'A/artifacts/roles_{seed}.zip')
    _,manual = read(B53/f'B/artifacts/roles_{seed}.zip')
    assert np.array_equal(old['final'],out['past'])
    assert np.array_equal(par['full_final'],out['current'])
    src = {'past':(old,'gate'),'manual':(manual,'gate'),'free':(out,'free_gate')}
    src['current'] = (par,'full_gate') if par['full_evidence'][-1] else src['past']
    src['final'] = (out,'final_gate') if out['chosen'][0]>=0 else src['current']
    return src,dict(past=out['past'],manual=manual['final'],current=out['current'],
                    final=out['final'],free=out['free'])


def roles(theta,task):
    rows = []
    for m in (16,24,32):
        pair = a.masks(theta,m)
        d,v,r = a.counts(pair)
        # Compare all-zero with all-one verification bits at each possible
        # fixed hit count on decision-only positions, within the same split.
        changes = task.change(d)
        flips = changes[:,:d-r+1]!=changes[:,r:]
        rows.append(dict(m=m,d=d,v=v,shared=r,unused=m-d-v+r,
                  flips=int(flips.sum()),cases=flips.size,
                  route=''.join('XDV*'[u+2*w] for u,w in pair.T.astype(int))))
    return rows


def deploy(seed,ident,nets,g,actions,src,weights,stream=554):
    gt = true_gain(seed)
    assert actions.tolist()==[[1,0,1],[0,0,1]]
    rows = []
    for n in NOVEL:
        ids,k,ans,fut = generate(seed,stream,n,SIZE)
        tape = digest(ids,k,ans,fut).tobytes().hex()
        x = dictionary(n,nets,g,actions)
        gross = x[ids,k,4]
        rank = np.argsort(np.argsort(-gross,axis=1,kind='stable'),axis=1)
        actual = rewards(n,nets,g,gt)[2]+PRICE
        truth = actual[k]*(ids==0)
        sample = realized(n,nets,g,gt,actions,ids,k,ans,fut,(rank<2)&(gross>min(PRICES)))
        j = np.arange(n+1)
        states = np.column_stack((np.full_like(j,n),j,np.ones_like(j),np.zeros_like(j)))
        tasks = a.Tasks(states,nets[0],g)
        law = betabinom.pmf(np.arange(33)[None,:],32,j[:,None]+1,n-j[:,None]+1)
        np.testing.assert_allclose(law.sum(1),1.,atol=2e-12,rtol=0)
        for tag,(ar,key) in src.items():
            ready = bool(ar[key+'_validation'][-1])
            pred = learn.estimate(unpack(ar,key),x.reshape(-1,5)).reshape(3,n+1)[ids,k] if ready else gross
            route = a.counts(a.masks(weights[tag],32))
            expected = (law*tasks.value(32,*route)).sum(1)
            err = (expected-actual)[k]*(ids==0)
            for price in PRICES:
                base = (rank<2)&(gross>price)
                buy = base&(pred>price)
                assert (buy.sum(1)<=2).all() and not (buy&~base).any()
                rows.append(dict(**ident,n=n,price=price,method=tag,
                      gain=((truth-price)*buy).sum(1).mean(),
                      observed=((sample-price)*buy).sum(1).mean(),
                      blocks=buy.sum(1).mean(),proposed=int(base.sum()),
                      abs_bias_sum=np.abs(err[base]).sum(),gate=int(ready),
                      tape=tape,decisions=digest(np.packbits(buy)).tobytes().hex()))
    return rows


def evaluate(row):
    seed = int(row['seed'])
    h,d = read(ROOT/f'artifacts/recovery_{seed}.zip')
    nets,g,actions,_,_ = prior(seed)
    src,weights = sources(seed,d)
    state = np.array([(n,k,1,0) for n in KNOWN for k in range(n+1)])
    tasks = a.Tasks(state,nets[0],g)
    lost = a.counts(a.masks(weights['current'],32))[2]>0
    ident = dict(panel=panel(row),seed=seed,lost=int(lost))
    res = dict(**ident,alarm=int(d['alarm'][0]),adopt=int(d['chosen'][0]>=0),
               checks=h['checks'],candidate=d['chosen'][0])
    pairs = []
    for name in ('ref','now','same','shuffled','free','final'):
        for index,(i,j) in enumerate(mon.PAIRS):
            label = ''.join(sorted('DVT'[d['order'][k]] for k in (i,j)))
            pairs.append(dict(**ident,version=name,pair=label,score=d[name+'_score'][index],
                linear=d[name+'_linear'][index],remembered=int(d['ref_score'][index]<mon.LIMIT)))
    for k,target,base,metric in [('linear','now','ref','linear'),('shuffled','shuffled','ref','score'),
                     ('no_history','same','now','score'),('residual','final','ref','score')]:
        res[k] = int(mon.detect(d[base+'_'+metric],d[target+'_'+metric]))
    role_rows = []
    for label,theta in weights.items():
        records = roles(theta,tasks)
        role_rows.extend(dict(**ident,method=label,**r) for r in records)
        for key in ('d','v','shared','flips'):
            res[label+'_'+key] = records[-1][key]
        res[label+'_all'] = int(all(r['shared']==0 and min(r['d'],r['v'])>0 for r in records))
    rows = deploy(seed,ident,nets,g,actions,src,weights)
    for label in weights:
        data = [z for z in rows if z['method']==label and z['price']==PRICE]
        for key in ('gain','observed','blocks'):
            res[label+'_'+key] = np.mean([z[key] for z in data])
        res[label+'_bias'] = sum(z['abs_bias_sum'] for z in data)/sum(z['proposed'] for z in data)
    gap = res['current_gain']-res['past_gain']
    res['improvement'] = gap
    for target in ('free','final'):
        delta = res[target+'_gain']-res['current_gain']
        ok = (res[target+'_shared']==0 and res[target+'_flips']==0 and
              min(res[target+'_d'],res[target+'_v'])>0)
        if target=='final':
            ok = ok and res['alarm'] and res['adopt']
        res[target+'_delta'] = delta
        res[target+'_repaired'] = int(lost and ok)
        res[target+'_strict'] = int(lost and ok and delta>=-TOL and gap+delta>TOL)
        res[target+'_soft'] = int(lost and ok and gap>TOL and delta>=-.05*gap-TOL)
    res['vs_free'] = res['final_gain']-res['free_gain']
    res['vs_manual'] = res['final_gain']-res['manual_gain']
    return res,role_rows,pairs,rows


def summarize(lines):
    ci,gates = [],[]
    for name,df in lines.groupby('panel'):
        for lost,frame in df.groupby('lost'):
            for metric,x in frame.drop(columns=['seed','panel','lost']).items():
                avg = x.mean()
                w = x.sem()*student.ppf(.975,len(x)-1) if len(x)>1 else np.nan
                ci.append(dict(panel=name,lost=lost,metric=metric,n=len(x),
                               mean=avg,lower=avg-w,upper=avg+w))
        bad,good = df[df.lost==1],df[df.lost==0]
        lo = bad.final_delta.mean()-bad.final_delta.sem()*student.ppf(.975,len(bad)-1)
        gates.append(dict(panel=name,damaged=len(bad),alerts=bad.alarm.sum(),
                  intact=len(good),false_alerts=good.alarm.sum(),repaired=bad.final_repaired.sum(),
                  strict=bad.final_strict.sum(),soft=bad.final_soft.sum(),
                  free_strict=bad.free_strict.sum(),lower_delta=lo))
    return pd.DataFrame(ci),pd.DataFrame(gates)


def main():
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(evaluate,COHORT))
    lines = pd.DataFrame([r[0] for r in results])
    lines.to_csv(OUT/'lines.csv',index=False)
    ci,gates = summarize(lines)
    ci.to_csv(OUT/'intervals.csv',index=False)
    gates.to_csv(OUT/'gates.csv',index=False)
    for i,name in enumerate(('roles','pairs','test'),1):
        frame = pd.DataFrame([item for r in results for item in r[i]])
        if name=='test':
            frame.to_csv(OUT/'test.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        else:
            frame.to_csv(OUT/(name+'.csv'),index=False)
    print(gates.to_string(index=False))
    z = gates.query("panel=='main16'").iloc[0]
    assert (z.damaged,z.intact)==(9,4)
    print('strict pass',bool(z.alerts>=8 and z.false_alerts==0 and z.strict>=8
                             and z.lower_delta>=0 and z.strict>z.free_strict))


if __name__=='__main__':
    main()
