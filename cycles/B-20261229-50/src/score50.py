"""Frozen decisions and exact transfer under the known simulator, outside fitting."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run50 import ROOT,ARMS,COHORT,ag,adapt,read,parent
from reference49 import true_gain,integrate

DEST = ROOT/'A' if sys.argv[1:]==['A'] else ROOT
OUT = DEST/'results'
CODES = np.linspace(0,1,101)
SIZES = [1,2,3,4,6,8,12,16,24,32,64,100]


def panel(row):
    return 'pilot' if row['group']=='pilot' else 'main'+row['origin']


def model(d,arm,j):
    return None if j<0 else {p:d[f'{arm}_{j}_{p}'] for p in 'ubvd'}


def evaluate(nets,train_g,g,arm,transform):
    rate,checker = nets
    signal = arm=='signal'
    x = ag.inputs(np.zeros_like(CODES),0,True)
    x[:,0] = 2*CODES-1
    z = transform(x)
    pred = ag.forecast(rate,z)
    use = ag.apply(pred,train_g)
    mu = .5+.088*x[:,0] if signal else np.full(len(x),.5)
    gain = g[0]+mu*(g[1]-g[0])
    empty = pd.DataFrame(dict(code=CODES,encoded=z[:,0],size=z[:,1],pred=pred,
                              use=use.astype(int),net=gain*use,regret=np.maximum(0,gain)-gain*use))
    summary = dict(p0=pred[0],p1=pred[-1],middle=pred[50],span=np.ptp(pred),
                   code_ratio=np.ptp(z[:,0])/2,worst=np.max(abs(pred-mu)),
                   uses=int(use.sum()),use0=int(use[0]),use1=int(use[-1]),
                   loss=empty.regret.mean(),loss1=empty.regret.iloc[-1])
    if not signal:
        # Only the first step depends on the placeholder. All later counts are positive.
        def step(s,t):
            f = ag.forecast(rate,s)
            diff = ag.forward(checker,ag.probe_inputs(s,t,16))[0][:,0]
            a = np.where((t<ag.LIMIT)&(diff>0),2,ag.apply(f,train_g).astype(int))
            return a,f,diff
        first = step(z,0)
        tail = [step(transform(ag.inputs(np.arange(t+1),t,True)),t)
                for t in range(1,ag.LIMIT+1)]
        # Memoization by first action is exact for cash and number of probes.
        answers = {}
        for a in np.unique(first[0]):
            i = np.flatnonzero(first[0]==a)[0]
            answers[a] = integrate([tuple(v[i:i+1] for v in first)]+tail,g,0,0,16)
        empty['first16'] = first[0]
        for field in ('net','probes','use'):
            empty[field+'16'] = [answers[a][field] for a in first[0]]
        summary.update(start16=int((first[0]==2).sum()),min16=empty.net16.min(),
                       center16=empty.net16.iloc[50],probes16=empty.probes16.mean())

    valid = []
    for n in SIZES:
        k = np.arange(n+1)
        real = transform(ag.inputs(k,n,True))
        score = ag.forecast(rate,real)
        act = ag.apply(score,train_g)
        actual = (k+1)/(n+2)
        reward = g[0]+actual*(g[1]-g[0])
        valid.append(dict(n=n,p0=score[0],pn=score[-1],use0=int(act[0]),usen=int(act[-1]),
                          net=np.mean(act*reward),regret=np.mean(np.maximum(0,reward)-act*reward),
                          mse=np.mean((score-actual)**2),uses=act.sum()))
    valid = pd.DataFrame(valid)
    last = valid.iloc[-1]
    summary.update(real=valid.net.mean(),real_mse=valid.mse.mean(),
                   real_span=last.pn-last.p0,extremes=int(last.use0==0 and last.usen==1))
    return empty,valid,summary


def analyze(row,tables):
    seed = int(row['seed'])
    ident = dict(panel=panel(row),seed=seed)
    h,d = read(DEST/f'artifacts/repair_{seed}.zip')
    nets,train_g,sha = parent(seed)
    assert h['base']==sha and np.array_equal(train_g,d['gain'])
    g = true_gain(seed)
    stats = {}
    def record(label,arm,transform):
        e,v,s = evaluate(nets,train_g,g,arm,transform)
        for key,df in [('empty',e),('real',v)]:
            tables[key].append(df.assign(**ident,arm=label))
        stats[label] = s

    record('original','delayed',lambda x:x)
    record('neutral','delayed',lambda x:np.column_stack((np.where(x[:,1]==-1,0.,x[:,0]),x[:,1])))
    record('signal_original','signal',lambda x:x)
    for arm in ARMS:
        j = int(d[arm+'_choice'][0])
        for i in range(2):
            b,bs,c,cs = d[arm+'_stats'][i]
            tables['selection'].append(dict(**ident,arm=arm,candidate=i,selected=int(j==i),
                train=d[arm+'_rows'][0],validation=d[arm+'_rows'][1],
                brier=b,brier_se=bs,cash=c,cash_se=cs,eligible=int(b>3*bs and c>3*cs)))
        chosen = model(d,arm,j)
        record(arm,arm,lambda x:adapt.encode(chosen,x,j))
        stats[arm]['choice'] = j
    old,sig = stats['original'],stats['signal']
    # Restoration means bypassing the sole changed component, not retraining.
    assert stats['neutral']['uses']==0 and old['use1']==1
    for arm in ('delayed','selected'):
        r = stats[arm]
        r.update(real_loss=old['real']-r['real'],retained=r['min16']/old['center16'],
                 sensitivity=r['real_span']/old['real_span'],saving=old['loss']-r['loss'])
        gates = dict(locate=r['choice']==0 and old['use1']==1,
                     compress=r['code_ratio']<=.20 and r['span']<=.03,
                     correct=r['uses']==0 and r['worst']<=.03,
                     preserve=r['extremes']==1 and r['sensitivity']>=.90 and r['real_loss']<=.00001,
                     transfer=r['start16']==101 and r['retained']>=.95)
        if arm=='delayed':
            gates['signal'] = sig['use0']==0 and sig['use1']==1 and sig['p1']-sig['p0']>=.8*(old['p1']-old['p0'])
        tables['gates'].append(dict(**ident,arm=arm,**{k:int(v) for k,v in gates.items()},
                                   passed=int(all(gates.values()))))
    for label,s in stats.items():
        tables['lines'].append(dict(**ident,arm=label,**s))


def main():
    tables = {k:[] for k in ['empty','real','selection','lines','gates']}
    for row in COHORT:
        analyze(row,tables)
    for key,rows in tables.items():
        df = pd.concat(rows,ignore_index=True) if key in ['empty','real'] else pd.DataFrame(rows)
        if key=='empty':
            df.to_csv(OUT/'empty.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        else:
            df.to_csv(OUT/(key+'.csv'),index=False)
    ci = []
    for (p,arm),group in pd.DataFrame(tables['lines']).groupby(['panel','arm']):
        for name,x in group.drop(columns=['panel','seed','arm','choice']).items():
            if x.isna().all():
                continue
            assert not x.isna().any()
            m = x.mean()
            w = x.sem()*student.ppf(.975,len(x)-1)
            ci.append(dict(panel=p,arm=arm,metric=name,n=len(x),mean=m,lower=m-w,upper=m+w))
    pd.DataFrame(ci).to_csv(OUT/'intervals.csv',index=False)
    print(pd.DataFrame(tables['gates']).drop(columns='seed').groupby(['panel','arm']).sum(min_count=1).to_string())
    print(pd.DataFrame(tables['lines']).groupby(['panel','arm','choice']).size())


if __name__=='__main__':
    main()
