"""Prespecified comparisons. Bootstrap independent whole lines within each panel."""
import pandas as pd
from train79 import np,OUT,RUNS,STORE,read,T,N,L,PANELS
from decide79 import SCENES,TAGS,NAMES,EARLY,CF
WINDOWS = dict(full=(0,64),post=(36,64),first=(36,44),late=(48,64),end=(56,64))
PARTIAL = ('source','price')


def indicators(a,best):
    return dict(correct=a==best,source_ok=a//2==best//2,price_ok=a%2==best%2)


def panel_data(panel,rows,timing):
    data = {}
    for scene in SCENES:
        meta,r = read(STORE/f'{panel}_{scene}.zip')
        info,log = read(STORE/f'{panel}_{scene}_weights.zip')
        assert meta['names']==NAMES and info['order']==list(CF)
        assert r['a'].shape==(len(NAMES),T,N) and ((r['a']>=0)&(r['a']<4)).all()
        if scene=='full':
            prefix = {k:a[:,:36] for k,a in r.items()}
            first = r['a'][:-1,36]
            g0 = log['g'][:,:37]
        for k in r:
            np.testing.assert_array_equal(prefix[k],r[k][:,:36])
        np.testing.assert_array_equal(first,r['a'][:-1,36])
        np.testing.assert_array_equal(g0,log['g'][:,:37])
        g = log['g']/info['scale']
        data[scene] = (r['a'],r['loss'].sum(-1),g,log['cf'])
        best = r['a'][-1]
        for j,who in enumerate(NAMES):
            tag = TAGS[j//8] if j<56 else who
            x = indicators(r['a'][j],best)
            x['loss'] = data[scene][1][j]
            if j<8:
                x.update(g_s=g[j,:,:,0],g_p=g[j,:,:,1])
            for label,(left,right) in WINDOWS.items():
                rows.append(dict(panel=panel,scene=scene,who=who,tag=tag,window=label,
                    checks=right-left,**{key:v[left:right].mean() for key,v in x.items()}))
            if tag in ('net','common','old78','zero','swap'):
                avg = {key:v.mean(axis=1) for key,v in x.items()}
                for t in range(T):
                    timing.append(dict(panel=panel,scene=scene,tag=tag,step=t+1,
                        **{key:v[t] for key,v in avg.items()}))
    return data


def evaluate(panel,k,data):
    def action(sc,tag='net'):
        return data[sc][0][NAMES.index(f'{tag}_{k}')]
    def loss(tag):
        i = NAMES.index(f'{tag}_{k}' if tag in TAGS else tag)
        return sum(data[sc][1][i,36:].mean(0) for sc in PARTIAL)/2
    def frac(sc,part,tag='net',start=36,stop=64):
        return indicators(action(sc,tag)[start:stop],data[sc][0][-1,start:stop])[part].mean(0)
    def weight(sc,i):
        return data[sc][2][k,48:,:,i].mean(0)
    d = dict(loss=loss('net'))
    for tag in [*TAGS[1:],'zero','constant','archive','rule','random','oracle']:
        d['vs_'+tag] = d['loss']-loss(tag)
    for sc in SCENES:
        d[sc+'_end'] = frac(sc,'correct',start=56)
    for sc,j in [('source',0),('price',1)]:
        keys = ['source_ok','price_ok']
        for key in keys:
            d[sc+'_'+key] = frac(sc,key,start=56)
        keep,change = keys[j],keys[1-j]
        cut,block = ['drop_s','drop_p'][::1 if j==0 else -1]
        d[sc+'_gain'] = frac(sc,keep)-frac(sc,keep,cut)
        d[sc+'_harm'] = frac(sc,change,block)-frac(sc,change)
        d[sc+'_gap'] = weight(sc,j)-weight(sc,1-j)
        best = data[sc][0][-1,36:]
        def same(tag,key):
            return indicators(data[sc][3][k,CF.index(tag)],best)[key].mean(0)
        d[sc+'_direct_gain'] = frac(sc,keep)-same(cut,keep)
        d[sc+'_direct_harm'] = same(block,change)-frac(sc,change)
        d[sc+'_direct_vs_mean'] = frac(sc,'correct')-same('mean','correct')
        d[sc+'_direct_vs_swap'] = frac(sc,'correct')-same('swap','correct')
    for code,yes,no,j in [('s0','source','none',0),('s1','full','price',0),
                          ('p0','price','none',1),('p1','full','source',1)]:
        d[code+'_direct'] = weight(yes,j)-weight(no,j)
        d[code+'_side'] = weight(yes,1-j)-weight(no,1-j)
    m = {key:v.mean() for key,v in d.items()}
    blocks = pd.DataFrame(dict(panel=panel,run=k,line=np.arange(L),
        **{key:v.reshape(L,4).mean(1) for key,v in d.items()}))
    gates = dict(accuracy=min(m[sc+'_end'] for sc in SCENES)>=.65,
        components=all(min(m[sc+'_source_ok'],m[sc+'_price_ok'])>=.8 for sc in PARTIAL),
        direct=min(v for key,v in m.items() if key.endswith('_direct'))>=.10,
        leakage=max(abs(v) for key,v in m.items() if key.endswith('_side'))<=.10,
        separation=min(m[sc+'_gap'] for sc in PARTIAL)>=.10,
        use=min(m[sc+'_gain'] for sc in PARTIAL)>=.02,
        inhibit=max(m[sc+'_harm'] for sc in PARTIAL)<=.03,
        payoff=max(m['vs_'+key] for key in ('swap','zero','common'))<0 and m['vs_old78']<=.02)
    return dict(panel=panel,run=k,passed=all(gates.values()),**gates,**m),blocks


def intervals(lines):
    rows = []
    for j,pan in enumerate(PANELS):
        df = lines[lines.panel==pan].drop(columns=['run','panel']).groupby('line').mean()
        ix = np.random.default_rng([7904,j]).integers(L,size=(10000,L))
        for key in df.columns:
            x = df[key].to_numpy()
            lo,hi = np.quantile(x[ix].mean(1),[.025,.975])
            rows.append(dict(panel=pan,metric=key,mean=x.mean(),low=lo,high=hi))
    return pd.DataFrame(rows)


def score():
    rows,timing,checks,blocks = [],[],[],[]
    for panel in PANELS:
        data = panel_data(panel,rows,timing)
        for k in RUNS:
            r,block = evaluate(panel,k,data)
            checks.append(r)
            blocks.append(block)
    d = pd.DataFrame(rows)
    d.to_csv(OUT/'runs.csv',index=False)
    d.groupby(['panel','scene','window','tag']).mean(numeric_only=True).to_csv(OUT/'summary.csv')
    pd.DataFrame(timing).groupby(['panel','scene','tag','step']).mean(numeric_only=True).to_csv(OUT/'timing.csv')
    c = pd.DataFrame(checks)
    c.to_csv(OUT/'criteria.csv',index=False)
    lines = pd.concat(blocks)
    lines.to_csv(OUT/'paired.csv',index=False)
    b = intervals(lines)
    b.to_csv(OUT/'bootstrap.csv',index=False)
    gates = list(c.columns[2:11])
    totals = c.groupby('panel')[gates].sum()
    totals.loc['same_runs'] = c.groupby('run')[gates].all().sum()
    totals.to_csv(OUT/'gates.csv')
    ci = b[b.metric.isin(['vs_swap','vs_common'])]
    negative = len(ci)==4 and (ci.high<0).all()
    print(c.iloc[:,:11].to_string(index=False))
    print(totals.to_string())
    print('All four loss intervals below zero:',negative)
    print('Confirmed:',bool(totals.loc['same_runs','passed']>=7 and negative))
    print(b.round(5).to_string(index=False))


if __name__=='__main__':
    score()
