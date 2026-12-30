"""Prespecified gates. Units for resampling are complete 256-line clusters."""
import pandas as pd
from train77 import np,OUT,RUNS,STORE,read,T,N,L,benefit
from decide77 import SCENES,PAIR,INITIAL,phases

WINDOWS = dict(full=(0,64),initial=(8,16),bad=(28,36),shared=(36,42),
               post=(42,64),first6=(42,48),middle=(48,56),end=(56,64))


def score():
    tape = read(STORE/'tape.zip')[1]
    mid = tape['middle'].repeat(2)
    original = INITIAL+2
    rows,timing,lines = [],[],{}
    for name in SCENES:
        meta,r = read(STORE/f'{name}.zip')
        p,c = phases(name,mid)
        gain = benefit(p,c)
        best = gain.argmax(-1)
        for i,who in enumerate(meta['names']):
            a = r['a'][i]
            assert a.shape==(64,N) and a.min()>=0 and a.max()<4
            tag = who.rstrip('0123456789') if who[-1].isdigit() and who!='rule76' else who
            hit = a==best
            old = a==original
            loss = r['loss'][i].sum(2)
            expected = (p*c).sum(2)-np.take_along_axis(gain,a[...,None],axis=-1)[...,0]
            for label,(left,right) in WINDOWS.items():
                z = slice(left,right)
                rows.append(dict(scene=name,who=who,tag=tag,window=label,
                    checks=right-left,correct=hit[z].mean(),original=old[z].mean(),
                    impaired=(a[z]==mid).mean(),b=(a[z]>=2).mean(),
                    loss=loss[z].mean(),expected=expected[z].mean()))
            if name in PAIR or name=='novel':
                lines[name,who] = dict(learn=(hit[8:16].sum(0)>=5)&(hit[28:36].sum(0)>=5),
                    finish=hit[56:].sum(0)>=5,post=loss[42:].mean(0),
                    shared=old[36:42].mean(0),shared_opt=hit[36:42].mean(0),
                    terminal=old[56:].mean(0),middle=old[48:56].mean(0),acc=hit[56:].mean(0))
            if tag in ('net','old','rule','swap'):
                for j in range(T):
                    timing.append(dict(scene=name,who=who,tag=tag,step=j+1,correct=hit[j].mean(),
                        original=old[j].mean(),impaired=(a[j]==mid).mean(),loss=loss[j].mean()))
    d = pd.DataFrame(rows)
    d.to_csv(OUT/'runs.csv',index=False)
    d.groupby(['scene','window','tag']).mean(numeric_only=True).to_csv(OUT/'summary.csv')
    pd.DataFrame(timing).to_csv(OUT/'timing.csv',index=False)
    return lines


def evaluate(lines):
    first,second = [read(STORE/f'{sc}.zip')[1] for sc in PAIR]
    for key in ('a','loss','diff'):
        np.testing.assert_array_equal(first[key][:,:42],second[key][:,:42])
    names = read(STORE/'return.zip')[0]['names']
    mask = np.array(names)!='oracle'
    np.testing.assert_array_equal(first['a'][mask,42],second['a'][mask,42])
    d = pd.read_csv(OUT/'runs.csv')
    assert (d.query('window=="full"').checks==64).all()
    rows,blocks = [],[]
    for k in RUNS:
        who = 'net'+str(k)
        a,b = [lines[sc,who] for sc in PAIR]
        q = a['learn']
        pair_ok = q&a['finish']&b['finish']
        joint = pair_ok.sum()/q.sum() if q.sum() else np.nan
        initial,bad = [d[(d.scene=='return')&(d.who==who)&(d.window==w)].correct.item()
                       for w in ('initial','bad')]
        restore,relapse,false = a['terminal'].mean(),b['acc'].mean(),b['terminal'].mean()
        def mix(key):
            return sum(lines[s,key]['post'] for s in PAIR)/2
        loss = mix(who)
        def versus(other):
            return loss-mix(other if other in ('rule','rule76','random','oracle') else other+str(k))
        delta = a['terminal']-b['terminal']
        mid = a['middle']-b['middle']
        memory = a['shared']-lines['return','swap'+str(k)]['shared']
        novel = lines['novel',who]['shared_opt']-lines['novel','swap'+str(k)]['shared_opt']
        passed = (min(initial,bad)>=.60 and min(restore,relapse)>=.75 and false<=.15 and
                  delta.mean()>=.60 and mid.mean()>=.35 and q.mean()>=.30 and joint>=.65
                  and max(versus(p).mean() for p in ['old','freeze','sham'])<0)
        data = dict(return_end=a['terminal'],brief_end=b['acc'],brief_false=b['terminal'],
            gap=delta,mid=mid,qualified=q,paired_success=pair_ok,loss=loss,memory=memory,novel=novel)
        for p in ['old','freeze','sham','rule','rule76','random','oracle']:
            data['vs_'+p] = versus(p)
        means = {key:z.mean() for key,z in data.items()}
        rows.append(dict(run=k,initial=initial,bad=bad,n=q.sum(),success=pair_ok.sum(),
            joint=joint,**means,passed=passed))
        blocks.append(pd.DataFrame(dict(run=k,line=np.arange(N)//2,sign=INITIAL,**data)))
    criteria = pd.DataFrame(rows)
    criteria.to_csv(OUT/'criteria.csv',index=False)
    print(criteria.round(4).to_string(index=False))
    raw = pd.concat(blocks)
    raw.to_csv(OUT/'paired.csv',index=False)
    group = raw.drop(columns=['run','sign']).groupby('line').mean()
    ix = np.random.default_rng(7704).integers(L,size=(10000,L))
    results = []
    for key in [*group.columns,'joint']:
        x = group[key if key!='joint' else 'paired_success'].to_numpy()
        z = x[ix].mean(1)
        mean = x.mean()
        if key=='joint':
            z /= group.qualified.to_numpy()[ix].mean(1)
            mean /= group.qualified.mean()
        low,high = np.quantile(z,[.025,.975])
        results.append(dict(metric=key,mean=mean,low=low,high=high))
    b = pd.DataFrame(results).set_index('metric')
    b.to_csv(OUT/'bootstrap.csv')
    print(b.round(6).to_string())
    hits = (criteria.memory>=.10).sum()
    print('Primary',int(criteria.passed.sum()),'of 8. Early memory',hits,'of 8. Interval above zero',
          bool(b.loc['memory','low']>0))


if __name__=='__main__':
    evaluate(score())
