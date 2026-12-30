"""Prespecified tests plus direct effects and censored latency diagnostics."""
import pandas as pd
from train80 import np,OUT,STORE,read,PANELS,RUNS,N,L
from decide80 import NAMES,TAGS,SINGLE,SCENES

PART = [s for s in SCENES if s.startswith(('price','source'))]
TESTS = ['off','eligible','recover','false_open','paired','use','harm','none','end','payoff']


def load(panel):
    data = {}
    for scene,(t,_) in SCENES.items():
        h,d = read(STORE/f'{panel}_{scene}.zip')
        assert h['names']==NAMES and h['start']==t+1 and h['scene']==scene
        assert d['a'].shape==(len(NAMES),64,N) and ((d['a']>=0)&(d['a']<4)).all()
        d['cost'] = d.pop('loss').sum(-1,dtype='i2')
        d.pop('diff')
        data[scene] = d
        if scene=='none':
            base = d
        for key in ('on','recent'):
            np.testing.assert_array_equal(d[key][:,:t+1],base[key][:,:t+1])
        np.testing.assert_array_equal(d['record'],base['record'])
        for key,end in [('a',t+1),('cost',t)]:
            ix = [i for i,n in enumerate(NAMES) if not n.startswith('cut') and n!='oracle']
            np.testing.assert_array_equal(d[key][ix,:end],base[key][ix,:end])
            for i in (24,32):
                np.testing.assert_array_equal(d[key][i:i+8,:end],d[key][:8,:end])
        for j in (0,1):
            same = bit(d['a'][:8],j)==bit(d['recent'],j)
            assert np.all(d['on'][...,j]|same)
    return data


def bit(a,j):
    return a%2 if j else a//2


def stats(panel,data):
    rows,times = [],[]
    for scene,d in data.items():
        t = SCENES[scene][0]
        for i,name in enumerate(NAMES):
            tag = name if name in SINGLE else name.rsplit('_',1)[0]
            a,b = d['a'][i],d['a'][-1]
            z = dict(loss=d['cost'][i],correct=a==b,source=a//2==b//2,price=a%2==b%2)
            if tag=='net':
                z.update(open_s=d['on'][i,:,:,0],open_p=d['on'][i,:,:,1])
            avg = {key:v.mean(1) for key,v in z.items()}
            for namewin,l,r in [('all',0,64),('middle',24,36),('early',t,t+12),
                                ('post',t,64),('end',56,64)]:
                rows.append(dict(panel=panel,scene=scene,tag=tag,who=name,window=namewin,
                                 checks=r-l,**{k:v[l:r].mean() for k,v in avg.items()}))
            if tag in ('net','lock','old79','recent','always'):
                for step in range(64):
                    times.append(dict(panel=panel,scene=scene,tag=tag,step=step+1,
                                      **{k:v[step] for k,v in avg.items()}))
    return rows,times


def compare(panel,k,data):
    def get(sc,tag='net',key='a'):
        who = tag if tag in SINGLE else f'{tag}_{k}'
        return data[sc][key][NAMES.index(who)]
    def mix(tag):
        return np.mean([get(sc,tag,'cost')[t:t+12].mean(0)
                        for sc in PART for t in [SCENES[sc][0]]],0)
    z = {'loss':mix('net')}
    for tag in ('lock','recent','always','old79','random','oracle'):
        z['vs_'+tag] = z['loss']-mix(tag)
    for sc in SCENES:
        z['end_'+sc] = (get(sc)[56:]==get(sc,'oracle')[56:]).mean(0)
    for j,key in enumerate(('s','p')):
        ref = bit(get('none','oracle')[36:],j)
        z['none_'+key] = ((bit(get('none','cut_'+key)[36:],j)==ref).astype(float)
                          -(bit(get('none')[36:],j)==ref)).mean(0)
    rows = []
    for sc in PART:
        t = SCENES[sc][0]
        j = int(sc.startswith('price'))
        on = data[sc]['on'][k,:,:,j]
        no = data['none']['on'][k,:,:,j]
        active = on[12:16].sum(0)>=3
        off = on[t-4:t].sum(0)<=1
        eligible = active&off
        back = on[t+4:t+8].sum(0)>=3
        false = no[t+4:t+8].sum(0)>=3
        paired = eligible&back&~false
        hit = np.stack([on[t+i-4:t+i].sum(0)>=3 for i in range(4,13)])
        latency = np.where(hit.any(0),hit.argmax(0)+4,13)
        ref = get(sc,'oracle')[t:t+12]
        a = get(sc)[t:t+12]
        def ok(x,b):
            return (bit(x,b)==bit(ref,b)).astype(float)
        def delta(b):
            alt = get(sc,('cut_s','cut_p')[b])[t:t+12]
            return (ok(a,b)-ok(alt,b)).mean(0)
        direct = ok(a,j)-ok(data[sc]['recent'][k,t:t+12],j)
        changed = (direct!=0).any(0)
        fields = dict(active=active,off=off,eligible=eligible,recover=eligible&back,
                      false_open=eligible&false,paired=paired,use=delta(j),harm=-delta(1-j),
                      direct=direct.mean(0),changed=paired&changed,
                      helped=paired&(direct.sum(0)>0),hurt=paired&(direct.sum(0)<0),
                      latency=eligible*latency,censored=eligible*(latency==13))
        for name,val in fields.items():
            z[name+'_'+sc] = val
        rows.append(pd.DataFrame(dict(panel=panel,run=k,scene=sc,series=np.arange(N),**fields)))
    r = {key:float(v.mean()) for key,v in z.items()}
    for sc in PART:
        for key in ('recover','false_open','latency','censored'):
            n = r['eligible_'+sc]
            r[key+'_'+sc] = r[key+'_'+sc]/n if n else np.nan
    gates = {key:all(r[key+'_'+sc]>=threshold for sc in PART)
             for key,threshold in [('off',.70),('eligible',.55),('recover',.60),
                                   ('paired',.40),('use',.02)]}
    for key,threshold in [('false_open',.20),('harm',.03)]:
        gates[key] = all(r[key+'_'+sc]<=threshold for sc in PART)
    gates.update(none=max(r['none_s'],r['none_p'])<=.03,
                 end=min(r['end_'+sc] for sc in SCENES)>=.65,
                 payoff=max(r['vs_'+key] for key in ('lock','recent','always'))<0
                        and r['vs_old79']<=.02)
    blocks = pd.DataFrame(dict(panel=panel,run=k,line=np.arange(L),
                          **{key:v.reshape(L,4).mean(1) for key,v in z.items()}))
    return dict(panel=panel,run=k,passed=all(gates.values()),**gates,**r),blocks,rows


def bootstrap(lines):
    out = []
    for j,p in enumerate(PANELS):
        df = lines[lines.panel==p].drop(columns=['run','panel']).groupby('line').mean()
        rng = np.random.default_rng([8003,j])
        ix = rng.integers(L,size=(10000,L))
        weights = np.array([np.bincount(i,minlength=L) for i in ix])/L
        draws = pd.DataFrame(weights @ df.to_numpy(),columns=df.columns)
        means = df.mean()
        for sc in PART:
            for field in ('recover','false_open','latency','censored'):
                key = field+'_'+sc
                draws[key] /= draws['eligible_'+sc]
                means[key] /= means['eligible_'+sc]
        for key in means.index:
            lo,hi = np.quantile(draws[key],[.025,.975])
            out.append(dict(panel=p,metric=key,mean=means[key],low=lo,high=hi))
    return pd.DataFrame(out)


def score():
    checks,lines,events,summary,timing = [],[],[],[],[]
    for panel in PANELS:
        data = load(panel)
        s,t = stats(panel,data)
        summary.extend(s)
        timing.extend(t)
        for k in RUNS:
            c,l,e = compare(panel,k,data)
            checks.append(c)
            lines.append(l)
            events.extend(e)
        del data
    runs = pd.DataFrame(summary)
    runs.to_csv(OUT/'runs.csv',index=False)
    runs.groupby(['panel','scene','tag','window']).mean(numeric_only=True).to_csv(OUT/'summary.csv')
    pd.DataFrame(timing).groupby(['panel','scene','tag','step']).mean().to_csv(OUT/'timing.csv')
    pd.concat(events).to_csv(OUT/'events.csv',index=False)
    c = pd.DataFrame(checks)
    c.to_csv(OUT/'criteria.csv',index=False)
    l = pd.concat(lines)
    l.to_csv(OUT/'lines.csv',index=False)
    b = bootstrap(l)
    b.to_csv(OUT/'bootstrap.csv',index=False)
    keys = ['passed']+TESTS
    totals = c.groupby('panel')[keys].sum()
    totals.loc['same_runs'] = c.groupby('run')[keys].all().sum()
    totals.to_csv(OUT/'gates.csv')
    passed = b[b.metric.isin(['vs_lock','vs_recent'])].high
    print(totals.to_string())
    print('Confirmed',bool(totals.loc['same_runs','passed']>=7 and len(passed)==4 and (passed<0).all()))
    print(b.round(6).to_string(index=False))


if __name__=='__main__':
    score()
