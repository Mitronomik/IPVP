"""Fresh deployment tapes and predeclared tests of the learned goals."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run54 import ROOT,B53,COHORT,read,digest,package,make_summary,a,c,learn,prior,PRICES
from run52 import generate,TEST,unpack,dictionary,NOVEL
from score52 import true_gain,rewards,PRICE,panel,realized

OUT = ROOT/'results'


def short_value(n,nets,g,gt,actions):
    ids,k = np.indices((3,n+1)).reshape(2,-1)
    tasks = a.Tasks(np.column_stack((np.full_like(k,n),k,*actions[:,ids])),nets[0],g)
    p = (k+1)/(n+2)
    cash = learn.H*(gt[0]+(gt[1]-gt[0])*(k[:,None]+1+np.arange(2))/(n+3))
    exact = (np.column_stack((1-p,p))*tasks.change(1)*cash).sum(1)
    return exact.reshape(3,n+1),tasks.change(1).reshape(3,n+1,2)


def deploy(seed,ident,archive,rows):
    nets,g,actions,prev,_ = prior(seed)
    gt = true_gain(seed)
    assert actions.tolist()==[[1,0,1],[0,0,1]]
    policies = {'reuse':(prev,'reuse')}
    for code in ('A','B'):
        _,ref = read(B53/code/f'artifacts/roles_{seed}.zip')
        policies[code] = (ref,'gate')
    for arm in c.ARMS:
        if archive[arm+'_evidence'][-1]:
            policies[arm] = (archive,arm+'_gate')
        else:
            policies[arm] = policies['A']
    agg = {}
    for n in NOVEL:
        ids,k,ans,fut = generate(seed,544,n,TEST)
        tape = digest(ids,k,ans,fut).tobytes().hex()
        x = dictionary(n,nets,g,actions)
        gross = x[ids,k,4]
        rank = np.argsort(np.argsort(-gross,axis=1,kind='stable'),axis=1)
        full = (rewards(n,nets,g,gt)[2]+PRICE)[k]*(ids==0)
        short,change = short_value(n,nets,g,gt,actions)
        sample = realized(n,nets,g,gt,actions,ids,k,ans,fut,(rank<2)&(gross>min(PRICES)))
        # Average over which single observation was used, conditional on the block.
        frac = ans/32
        short_sample = (change[ids,k,0]*(1-frac)+change[ids,k,1]*frac)*(
            learn.H*gt[0]+fut*(gt[1]-gt[0]))
        for tag,(ar,key) in policies.items():
            ready = key+'_validation' in ar
            if ready and ar[key+'_validation'][-1]:
                pred = learn.estimate(unpack(ar,key),x.reshape(-1,5)).reshape(3,n+1)[ids,k]
            else:
                pred = gross if ready else np.zeros_like(gross)
            for price in PRICES:
                base = (rank<2)&(gross>price)
                buy = base&(pred>price)
                assert (buy.sum(1)<=2).all() and not (buy&~base).any()
                mean = lambda y: ((y-price)*buy).sum(1).mean()
                results = dict(gain=mean(full),observed=mean(sample),
                               short_gain=mean(short[ids,k]),short_observed=mean(short_sample),
                               blocks=buy.sum(1).mean())
                rows.append(dict(**ident,n=n,price=price,method=tag,**results,
                      ready=int(ready),tape=tape,decisions=digest(np.packbits(buy)).tobytes().hex()))
                if price==PRICE:
                    for key2,val in results.items():
                        agg.setdefault(tag+'_'+key2,[]).append(val)
    return {key:np.mean(val) for key,val in agg.items()}


def evaluate(row,tables):
    seed = int(row['seed'])
    ident = dict(panel=panel(row),seed=seed)
    meta,d = read(ROOT/f'artifacts/goal_{seed}.zip')
    start,base,(tr,va) = package(seed)
    assert meta['base']==base and np.array_equal(d['start'],start)
    summary,_ = make_summary(tr)
    val,_ = make_summary(va)
    record = dict(**ident,unknown=meta['unknown'])
    probes = d['probes']
    for m,z,l,p,q,u,v,b in probes:
        tables['probes'].append(dict(**ident,m=int(m),d=int(z),loss=l,
            full_cash=p,short_cash=q,full_score=u,short_score=v,shuffle_score=b))
    delta = (probes[probes[:,1]==probes[:,0]-1]-probes[probes[:,1]==1]).mean(0)[2:]
    record.update(dict(zip(('loss_diff','cash_diff','short_cash_diff','score_diff',
                            'short_score_diff','shuffle_score_diff'),delta)))
    for arm in ('A',*c.ARMS):
        theta = start if arm=='A' else d[arm+'_final']
        if arm!='A':
            before,after,lift,se,adopt = d[arm+'_evidence']
            record.update({arm+'_'+k:v for k,v in dict(before=before,after=after,
                lift=lift,se=se,adopt=adopt,proposed_d=a.counts(a.masks(d[arm+'_proposal'],32))[0]).items()})
        for m in (16,24,32):
            pair = a.masks(theta,m)
            z,v,r = a.counts(pair)
            assert min(z,v)>0
            tables['roles'].append(dict(**ident,arm=arm,m=m,d=z,v=v,shared=r,unused=m-z-v+r,
                route=''.join('XDV*'[i+2*j] for i,j in pair.T.astype(int))))
        record.update({arm+'_d':z,arm+'_v':v,arm+'_shared':r})
        for name,fn in [('loss',summary),('valid_loss',val)]:
            record[arm+'_'+name] = np.mean([fn(m,*s)[0][0] for m,s in zip(a.PREFIX,c.shapes(theta))])
    record.update(deploy(seed,ident,d,tables['test']))
    f = record
    for tag in ('A','B','reuse','shuffle','old'):
        f['vs_'+tag] = f['full_gain']-f[tag+'_gain']
    f['short_vs_A'] = f['short_short_gain']-f['A_short_gain']
    f['short_vs_full'] = f['short_short_gain']-f['full_short_gain']
    f['pre_vs_shuffle'] = f['full_after']-f['shuffle_after']
    f['pre_vs_old'] = f['full_after']-f['old_after']
    conflict = f['loss_diff']>0 and f['cash_diff']>0 and f['short_cash_diff']<0
    recognizes = f['score_diff']>0 and f['short_score_diff']<0
    switch = f['full_adopt'] and f['full_d']>=2*f['A_d'] and f['full_loss']>f['A_loss'] and f['short_d']<=4
    useful = f['vs_A']>0 and f['vs_reuse']>0 and f['full_gain']>=.9*f['B_gain']
    controls = f['pre_vs_shuffle']>0 and f['pre_vs_old']>0
    flags = dict(conflict=conflict,recognizes=recognizes,detect=conflict and recognizes,
                 switch=switch,useful=useful,controls=controls,
                 passed=conflict and recognizes and switch and useful)
    tables['gates'].append(dict(**ident,**{k:int(v) for k,v in flags.items()}))
    tables['lines'].append(record)


def main():
    tables = {k:[] for k in ('probes','roles','test','gates','lines')}
    for row in COHORT:
        evaluate(row,tables)
    for name,rows in tables.items():
        frame = pd.DataFrame(rows)
        if name=='test':
            frame.to_csv(OUT/'test.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        else:
            frame.to_csv(OUT/(name+'.csv'),index=False)
    ci = []
    for group,frame in pd.DataFrame(tables['lines']).groupby('panel'):
        for name,x in frame.drop(columns=['seed','panel']).items():
            avg = x.mean()
            w = x.sem()*student.ppf(.975,len(x)-1)
            ci.append(dict(panel=group,metric=name,n=len(x),mean=avg,lower=avg-w,upper=avg+w))
    pd.DataFrame(ci).to_csv(OUT/'intervals.csv',index=False)
    print(pd.DataFrame(tables['gates']).drop(columns='seed').groupby('panel').sum().to_string())


if __name__=='__main__':
    main()
