"""Prespecified paired comparisons and secondary diagnostics."""
import pandas as pd
from train76 import np,OUT,RUNS,STORE,read,forward,T,N,H
from decide76 import SCENES,PRIMARY,BOUND,NAMES,FIXED,setup
from baseline76 import benefit


def metrics():
    rows,timing,decode = [],[],[]
    post = {}
    models = [read(STORE/f'fit_{k}.zip')[1] for k in RUNS]
    for name in SCENES:
        meta,r = read(STORE/f'{name}.zip')
        assert meta['names']==NAMES
        p,c,s,v = setup(name)
        gain = benefit(p,c)
        best = gain.argmax(-1)
        for i,who in enumerate(NAMES):
            a = r['a'][i]
            assert a.shape==(T,N) and (a>=0).all() and (a<4).all()
            loss = r['loss'][i].sum(2)
            expected = (p*c).sum(2)-np.take_along_axis(gain[:,0,:],a,axis=1)
            opt = a==best
            post[name,who] = loss[32:].mean(0)
            for tag,left,right in [('full',0,64),('post',32,64),('end',48,64),
                                   ('early6',BOUND[name],BOUND[name]+6)]:
                z = slice(left,right)
                rows.append(dict(scene=name,who=who,window=tag,checks=right-left,
                    share_a=(a[z]<2).mean(),plus=(a[z]%2).mean(),opt=opt[z].mean(),
                    loss=loss[z].mean(),expected=expected[z].mean()))
            if who.startswith('net') or who=='rule':
                for t in range(T):
                    timing.append(dict(scene=name,who=who,t=t+1,share_a=(a[t]<2).mean(),
                                       plus=(a[t]%2).mean(),opt=opt[t].mean(),loss=loss[t].mean()))
            if who.startswith('net'):
                m = models[i]
                x = np.concatenate((r['loss'][i]/6,np.eye(4)[a],r['diff'][i,:,:,None]),axis=2)
                h = forward(m,x)[0][:-1]
                pred = h @ m['decoder'][:-1]+m['decoder'][-1]
                for t in range(T):
                    decode.append(dict(scene=name,who=who,t=t+1,
                        source=((pred[t,:,0]>.5)==s[t]).mean(),price=((pred[t,:,1]>.5)==v[t]).mean(),
                        both=(((pred[t,:,0]>.5)==s[t])&((pred[t,:,1]>.5)==v[t])).mean()))
    d = pd.DataFrame(rows)
    d.to_csv(OUT/'runs.csv',index=False)
    d['strategy'] = d.who.str.replace(r'^(net|freeze|sham)[0-7]$',r'\1',regex=True)
    d.groupby(['scene','window','strategy']).mean(numeric_only=True).to_csv(OUT/'summary.csv')
    for title,values in [('timing',timing),('decode',decode)]:
        pd.DataFrame(values).to_csv(OUT/(title+'.csv'),index=False)
    return d,post


def evaluate(d,post):
    late = d[d.window=='end'].set_index(['scene','who'])
    loss = d[d.window=='post'].set_index(['scene','who']).loss.unstack()
    mix = loss.loc[list(PRIMARY)].mean()
    fixed = mix.loc[list(FIXED)].idxmin()
    rows = []
    for k in RUNS:
        who = 'net'+str(k)
        f = late.xs(who,level='who')
        a,b = f.share_a,f.plus
        dx = [a.source-a.stable,a.both-a.price]
        dy = [b.price-b.stable,b.both-b.source]
        side = max(map(abs,[a.price-a.stable,a.both-a.source,b.source-b.stable,b.both-b.price]))
        floor = f.loc[list(PRIMARY)].opt.min()
        matched_a,matched_b = a.source-a.matched,b.matched-b.source
        fz = mix[who]-mix['freeze'+str(k)]
        gap = mix[who]-mix[fixed]
        regret = loss.loc['stable',who]-loss.loc['stable','b0']
        checks = d.query('window=="full"').checks
        passed = (min(dx+dy)>=.4 and side<=.15 and floor>=.6 and min(matched_a,matched_b)>=.4
                  and fz<0 and gap<0 and regret<=.1 and (checks==64).all())
        rows.append(dict(run=k,source_0=dx[0],source_1=dx[1],price_0=dy[0],price_1=dy[1],
            max_side=side,min_opt=floor,match_a=matched_a,match_plus=matched_b,
            loss=mix[who],fixed=fixed,vs_fixed=gap,vs_freeze=fz,
            stable_regret=regret,vs_rule=mix[who]-mix.rule,passed=passed))
    r = pd.DataFrame(rows)
    r.to_csv(OUT/'criteria.csv',index=False)
    print(r.round(5).to_string(index=False))
    print('Primary cases passed',r.passed.sum(),'of',len(r))
    series = {}
    for who in NAMES:
        series[who] = np.mean([post[sc,who] for sc in PRIMARY],axis=0)
    for tag in ('net','freeze','sham'):
        series[tag] = np.mean([series[tag+str(k)] for k in RUNS],axis=0)
    pd.DataFrame(series).to_csv(OUT/'paired.csv',index_label='line')
    rng = np.random.default_rng(7604)
    ix = rng.integers(N,size=(10000,N))
    intervals = []
    for name in [*FIXED,'random','freeze','sham','rule','oracle','best_fixed']:
        if name=='best_fixed':
            delta = series['net'][ix].mean(1)-np.min([series[q][ix].mean(1) for q in FIXED],axis=0)
            diff = series['net']-series[fixed]
        else:
            diff = series['net']-series[name]
            delta = diff[ix].mean(1)
        low,high = np.quantile(delta,[.025,.975])
        intervals.append(dict(other=name,loss_delta=diff.mean(),low=low,high=high))
    b = pd.DataFrame(intervals).set_index('other')
    b.to_csv(OUT/'bootstrap.csv')
    print(b.round(6).to_string())
    print('Beats rule',int((r.vs_rule<0).sum()),'of',len(r),
          'strong',bool(((r.vs_rule<0)&r.passed).sum()>=7 and b.loc['rule','high']<0))


if __name__=='__main__':
    evaluate(*metrics())
