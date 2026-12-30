"""Prespecified gates by training, paired lines, and replicated comparisons."""
import pandas as pd
from train78 import np,OUT,RUNS,STORE,read,T,N,L,PANELS
from decide78 import SCENES,TAGS,NAMES,EARLY
WINDOWS = dict(full=(0,64),initial=(8,16),middle=(28,36),post=(36,64),first=(36,44),
               adapt=(48,56),end=(56,64))
PARTIAL = ('source','price')


def indicators(a,best):
    return dict(correct=a==best,source_ok=a//2==best//2,price_ok=a%2==best%2,
        old_source=a//2==EARLY//2,old_price=a%2==EARLY%2,
        old=a==EARLY,recent=a==(EARLY^3))


def panel_data(panel,rows,timing):
    data = {}
    for scene in SCENES:
        meta,r = read(STORE/f'{panel}_{scene}.zip')
        assert meta['names']==NAMES
        assert r['a'].shape==(len(NAMES),T,N) and ((r['a']>=0)&(r['a']<4)).all()
        if scene=='full':
            prefix = {k:a[:,:36] for k,a in r.items()}
            first = r['a'][:-1,36]
        for k in r:
            np.testing.assert_array_equal(prefix[k],r[k][:,:36])
        np.testing.assert_array_equal(first,r['a'][:-1,36])
        data[scene] = (r['a'],r['loss'].sum(-1))
        best = r['a'][-1]
        for j,who in enumerate(NAMES):
            tag = TAGS[j//8] if j<56 else who
            x = indicators(r['a'][j],best)
            x['loss'] = data[scene][1][j]
            for label,(left,right) in WINDOWS.items():
                rows.append(dict(panel=panel,scene=scene,who=who,tag=tag,window=label,
                    checks=right-left,**{key:v[left:right].mean() for key,v in x.items()}))
            if tag in ('net','old77','rule','swap_s','swap_p','reset'):
                avg = {key:v.mean(axis=1) for key,v in x.items()}
                for t in range(T):
                    timing.append(dict(panel=panel,scene=scene,tag=tag,step=t+1,
                        **{key:v[t] for key,v in avg.items()}))
    return data


def evaluate(panel,k,data):
    def action(sc,tag='net'):
        return data[sc][0][NAMES.index(f'{tag}_{k}')]
    def loss(offset):
        i = k+offset if offset<56 else offset
        return sum(data[sc][1][i,36:].mean(0) for sc in PARTIAL)/2
    def frac(sc,part,tag='net',start=36,stop=44):
        return indicators(action(sc,tag)[start:stop],data[sc][0][-1,start:stop])[part].mean(0)
    x = action('full')
    initial = (x[8:16]==EARLY).sum(0)
    middle = (x[28:36]==(EARLY^3)).sum(0)
    qualified = (initial>=5)&(middle>=5)
    paired = qualified.copy()
    d = dict(initial=initial/8,middle=middle/8,qualified=qualified,loss=loss(0))
    for j,key in [(8,'old77'),(16,'old76'),(40,'reset'),(48,'freeze'),(56,'rule'),
                  (57,'random'),(58,'oracle')]:
        d['vs_'+key] = loss(0)-loss(j)
    for sc in SCENES:
        d[sc+'_end'] = frac(sc,'correct',start=56,stop=64)
    for sc,rest,other in [('source','s','p'),('price','p','s')]:
        paired &= d[sc+'_end']>=5/8
        for key in ('source_ok','price_ok','old'):
            d[sc+'_'+key] = frac(sc,key,start=56,stop=64)
        keep,change = ('source_ok','price_ok') if sc=='source' else ('price_ok','source_ok')
        d[sc+'_gain'] = frac(sc,keep)-frac(sc,keep,'swap_'+rest)
        d[sc+'_harm'] = frac(sc,change,'swap_'+other)-frac(sc,change)
        d[sc+'_cross_keep'] = frac(sc,change)-frac(sc,change,'swap_'+rest)
        d[sc+'_cross_other'] = frac(sc,keep)-frac(sc,keep,'swap_'+other)
    d['paired'] = paired
    for code,yes,no,direct,side in [
        ('s0','source','none','old_source','old_price'),('s1','full','price','old_source','old_price'),
        ('p0','price','none','old_price','old_source'),('p1','full','source','old_price','old_source')]:
        for suffix,key in [('_direct',direct),('_side',side)]:
            d[code+suffix] = frac(yes,key,start=48,stop=56)-frac(no,key,start=48,stop=56)
    means = {key:v.mean() for key,v in d.items()}
    blocks = pd.DataFrame(dict(panel=panel,run=k,line=np.arange(L),
        **{key:v.reshape(L,4).mean(1) for key,v in d.items()}))
    m = means
    joint = paired.sum()/qualified.sum() if qualified.any() else np.nan
    gates = dict(basics=min(m['initial'],m['middle'])>=.6,
        accuracy=min(m[sc+'_end'] for sc in SCENES)>=.65,
        components=all(min(m[sc+'_source_ok'],m[sc+'_price_ok'])>=.8 and m[sc+'_old']<=.15 for sc in PARTIAL),
        direct=min(v for key,v in m.items() if key.endswith('_direct'))>=.35,
        leakage=max(abs(v) for key,v in m.items() if key.endswith('_side'))<=.15,
        pair=m['qualified']>=.30 and joint>=.50,
        improvement=m['vs_freeze']<0)
    memory = dict(use=min(m[sc+'_gain'] for sc in PARTIAL)>=.05,
        inhibit=max(m[sc+'_harm'] for sc in PARTIAL)<=.03,
        specific=max(abs(v) for key,v in m.items() if '_cross_' in key)<=.05)
    return dict(panel=panel,run=k,n=qualified.sum(),success=paired.sum(),joint=joint,
        behavior=all(gates.values()),memory=all(memory.values()),passed=all(gates.values()) and all(memory.values()),
        **gates,**memory,**means),blocks


def intervals(lines):
    rows = []
    for j,pan in enumerate(PANELS):
        df = lines[lines.panel==pan].drop(columns=['run','panel']).groupby('line').mean()
        ix = np.random.default_rng([7804,j]).integers(L,size=(10000,L))
        for key in [*df.columns,'joint']:
            x = df['paired' if key=='joint' else key].to_numpy()
            y,avg = x[ix].mean(1),x.mean()
            if key=='joint':
                y /= df.qualified.to_numpy()[ix].mean(1)
                avg /= df.qualified.mean()
            lo,hi = np.quantile(y,[.025,.975])
            rows.append(dict(panel=pan,metric=key,mean=avg,low=lo,high=hi))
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
    both = c.groupby('run')[['behavior','memory','passed']].all()
    gains = b[b.metric.isin(['source_gain','price_gain'])]
    positive = len(gains)==4 and (gains.low>0).all()
    print(c.iloc[:,:18].to_string(index=False))
    print('Same runs, both panels')
    print(both.to_string())
    print('All four gain intervals above zero:',positive)
    print('Confirmed:',bool(both.passed.sum()>=7 and positive))
    print(b[b.metric.isin(['initial','middle','joint','source_end','price_end','full_end','none_end',
        'source_gain','source_harm','price_gain','price_harm','loss','vs_old77','vs_rule','vs_freeze'])]
        .round(5).to_string(index=False))


if __name__=='__main__':
    score()
