"""Counterfactual outcomes. Read-only access to both sets of frozen decisions."""
import pandas as pd
from scipy.stats import t as student
from run60 import (ROOT,STORE,read,net,filehash,policy,profile,partial,SPLITS,
                   ProcessPoolExecutor,D,np)
from score58 import fault,check

OUT = ROOT/'results'
ARMS = net.ARMS


def evaluate(seed):
    path = STORE/f'plan_{seed}.zip'
    _,d = read(path)
    meta,f = read(STORE/f'final_{seed}.zip')
    assert filehash(path)==meta['plans'] and filehash(STORE/'models.zip')==meta['models']
    weights = d['weights']
    signals = np.stack([profile(w) for w in weights])
    bad = [fault(z) for z in weights]
    assert all(len(item)==1 for item in bad)
    rows = []
    for branch in net.HISTORIES:
        small = branch=='partial'
        pre = 'partial_' if small else ''
        for i,k in enumerate(d['idx']):
            j = f[branch+'_active'][i]
            old = d['old'][i]
            radius = int(d['radius'][i])
            seen = np.unpackbits(d['seen'][i])[:len(D)].astype(bool)
            stale = partial(signals[k]) if small else signals[k].round(4)
            gap = np.linalg.norm(signals[j]-stale)/max(np.linalg.norm(stale),1e-12)
            initial = d[pre+'intent'][i]
            p0 = d[pre+'prob'][i,initial]
            scores = f[branch+'_p'][i]
            row = dict(seed=seed,episode=i,branch=branch,prior_id=d['ids'][k],active_id=d['ids'][j],
                       prior_fault=bad[k][0],fault=bad[j][0],gap=gap,surprise=int(gap>.10),
                       p0=p0,intent=initial,p_after_old=scores[initial],p_after_max=scores[f[branch+'_revise'][i]],
                       preview_m=d[pre+'preview'][i,initial,0],preview_j=d[pre+'preview'][i,initial,1])
            codes = []
            for a,(m,pos) in enumerate(f[branch+'_requests'][i]):
                code,_,_,src = check(weights[j],old,radius,seen,a,m,pos)
                codes.append(code)
                tag = 'RSV'[a]
                row.update({tag+'_m':m,tag+'_j':pos,tag+'_code':int(code),tag+'_src':src})
            assert sum(c>0 for c in codes)<=1
            row['possible'] = int(max(codes)>0)
            for tag in ARMS:
                a = f[branch+'_'+tag][i]
                assert codes[a]>=0
                row[tag] = a
                row[tag+'_hit'] = int(codes[a]>0)
            assert row['keep']==initial
            row['changed'] = int(row['revise']!=initial)
            row['opportunity'] = row['possible']-row['keep_hit']
            row['saved'] = int(row['revise_hit'] and not row['keep_hit'])
            row['harm'] = int(not row['revise_hit'] and row['keep_hit'])
            rows.append(row)
    return rows


def subsets(line):
    usual = line[line.branch=='stable']
    rare = line[line.branch=='change']
    extra = line[line.branch=='partial']
    main = line[line.branch!='partial']
    surprise = main[main.surprise==1]
    return dict(stable=usual,change=rare,partial=extra,surprise=surprise,
                high=surprise[surprise.p0>=.7],mixture=main,
                changed_fault=rare[rare.fault!=rare.prior_fault],
                unchanged_fault=rare[rare.fault==rare.prior_fault])


def statistics(df):
    rows = []
    for seed,line in df.groupby('seed'):
        for name,group in subsets(line).items():
            if group.empty:
                continue
            weights = np.where(group.branch=='stable',.8,.2) if name=='mixture' else np.ones(len(group))
            for tag in ARMS:
                ok = group[tag+'_hit'].to_numpy()
                was = group.keep_hit.to_numpy()
                opp = group.opportunity.to_numpy()
                flip = (group[tag]!=group.intent).to_numpy()
                def rate(x,base=None):
                    v = weights if base is None else weights*base
                    return (v*x).sum()/v.sum() if v.sum() else np.nan
                rows.append(dict(seed=seed,subset=name,arm=tag,n=len(ok),success=rate(ok),
                     recover=rate(ok,opp),loss=rate(1-ok,was),switch=rate(flip),reachable=rate(group.possible),
                     rescued=int((ok*opp).sum()),opportunities=int(opp.sum()),harmed=int(((1-ok)*was).sum()),
                     working=int(was.sum()),hits=int(ok.sum()),changes=int(flip.sum())))
    stats = pd.DataFrame(rows)
    stats.to_csv(OUT/'lines.csv',index=False)
    mean = stats.groupby(['subset','arm']).agg(lines=('seed','size'),rescue_lines=('recover','count'),
                 **{k:(k,'mean') for k in ('success','recover','loss','switch','reachable')},
                 **{k:(k,'sum') for k in ('n','rescued','opportunities','harmed','working','hits','changes')}).reset_index()
    mean.to_csv(OUT/'summary.csv',index=False)
    diffs = []
    for group,part in stats.groupby('subset'):
        s = part.pivot(index='seed',columns='arm',values='success')
        for tag in ARMS[1:]:
            delta = s.revise-s[tag]
            margin = student.ppf(.975,len(delta)-1)*delta.sem() if len(delta)>1 else np.nan
            diffs.append(dict(subset=group,control=tag,n=len(delta),delta=delta.mean(),
                           low=delta.mean()-margin,high=delta.mean()+margin))
    ci = pd.DataFrame(diffs)
    ci.to_csv(OUT/'paired.csv',index=False)
    print(mean.query("arm=='revise' or subset=='mixture'").round(5).to_string(index=False))
    print(ci.query("subset in ['surprise','partial','mixture']").round(6).to_string(index=False))
    a = mean.query("arm=='revise'").set_index('subset')
    lower = ci.set_index(['subset','control']).low
    def win(group,tag):
        return lower.get((group,tag),-np.inf)>0
    def recover(group):
        return group in a.index and a.loc[group,'rescue_lines']>=3 and a.loc[group,'recover']>=.7
    print('Main:',recover('surprise') and a.loc['stable','loss']<=.05 and
          win('surprise','keep') and win('surprise','counter') and win('mixture','keep'))
    print('History:',win('mixture','current') and win('mixture','greedy'))
    print('Partial:',recover('partial') and win('partial','keep'))


def load_cases():
    return pd.concat([pd.read_csv(OUT/f'{name}.csv.gz',float_precision='round_trip')
                      for name in net.HISTORIES],ignore_index=True)


if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        output = list(pool.map(evaluate,[s for s in SPLITS if SPLITS[s]=='test']))
    df = pd.DataFrame([row for part in output for row in part])
    for name,part in df.groupby('branch'):
        part.to_csv(OUT/f'{name}.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    statistics(df)
