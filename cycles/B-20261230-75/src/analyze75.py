"""Exploratory paired diagnostics. No updates to training, decisions or primary tests."""
import numpy as np
import pandas as pd
from train75 import profile,resources,predict,features,STORE,RUNS,LAWS,HOLD,read,sub,B74,policy,R
from decide75 import CASES,SCENES,M
from score75 import OUT,STALLED


def behavior():
    rows,streams,traps,weights,effects = [],[],[],[],[]
    base = {k:profile(resources(k),np.arange(2)) for k in STALLED}
    nets = {k:sub(read(B74/f'fit_{k}.zip')[1],'net') for k in STALLED}
    for k in STALLED:
        _,w = read(STORE/f'fit_{k}.zip')
        for tag in ('moving','fixed'):
            v = sub(w,tag)
            for i in range(R):
                pi,tr = policy(dict(v,choice=[i]),base[k])
                for tok,node,sign in np.ndindex(2,4,2):
                    p = pi[tok,node,sign]
                    weights.append(dict(run=k,task=tag,start=i,selected=int(i==v['choice'][0]),
                        score=v['trace'][-1,i],token=tok,node=node,signal=sign,
                        mode=p.argmax(),check=p[2:].sum(),p0=p[0],p1=p[1],p2=p[2],p3=p[3]))
    for line in HOLD:
        for j,law in enumerate(LAWS):
            _,a = read(STORE/f'choices_{line}_{law}.zip')
            def draw(seed):
                return np.random.default_rng([seed,line,j]).random((2,M))
            world = draw(7506)<.5
            first = draw(7507)
            error2 = draw(7508)>=.95
            np.testing.assert_array_equal(world,a['world'])
            np.testing.assert_array_equal(error2,a['check']!=world)
            t = np.arange(M)
            for name,low in dict(stable=t>=64,drop32=t>=32,drop20=t>=20,
                                 drop44=t>=44,restore=(t>=20)&(t<44)).items():
                error = a['signal'][SCENES.index(name)]!=world
                np.testing.assert_array_equal(error,first>=np.where(low,.50,.995))
                for z in (0,1):
                    mask = world==z
                    streams.append(dict(scene=name,world=z,n=mask.sum(),wrong=(error&mask).sum(),
                        sensor_errors=(error2&mask).sum(),joint=(error&error2&mask).sum()))
            for k in STALLED:
                d = sub(a,str(k))
                for scene in SCENES:
                    sig = a['signal'][SCENES.index(scene)]
                    i = CASES.index((scene,'agent'))
                    asked = d['plan'][i]>=2
                    buy = d['buy'][i]
                    for other in ('fixed','sham'):
                        h = CASES.index((scene,other))
                        effects.append(dict(run=k,scene=scene,other=other,n=sig.size,
                            states=(d['node'][h]!=d['node'][i]).sum(),
                            plans=(d['plan'][h]!=d['plan'][i]).sum(),buys=(d['buy'][h]!=buy).sum()))
                    for sign in (0,1):
                        for half in (1,2):
                            mask = (sig==sign)&((t//32+1)==half)
                            rows.append(dict(run=k,scene=scene,half=half,signal=sign,n=mask.sum(),
                                checks=(asked&mask).sum(),changes=(buy&mask).sum(),
                                wrong=(mask&(sig!=world)).sum(),corrected=(mask&(sig!=world)&(buy==world)).sum(),
                                spoiled=(mask&(sig==world)&(buy!=world)).sum()))
                i = CASES.index(('drop32','old'))
                paid = d['paid'][i,:,:32]
                n = (paid>=0).sum(1)
                agree = (paid==a['signal'][0,:,:32]).sum(1)
                choices = []
                for sign in (0,1):
                    gain = predict(nets[k],features(base[k],np.full(2,sign),n,agree))
                    choices.append(np.column_stack((np.zeros(2),gain)).argmax(1))
                lock = (choices[0]<2)&(choices[1]<2)
                assert (d['plan'][i,lock,32:]<2).all()
                new = d['plan'][CASES.index(('drop32','agent')),:,32:]>=2
                traps.append(dict(run=k,n=2,locked=lock.sum(),new12=new[lock,:12].any(1).sum(),
                                  new32=new[lock].any(1).sum()))
    for name,data,keys in [('locked',traps,['run']),('sensor',streams,['scene','world']),
                           ('signals',rows,['scene','half','signal']),('feedback',effects,['scene','other'])]:
        result = pd.DataFrame(data).drop(columns=[] if name in ('locked','sensor') else ['run'])
        result = result.groupby(keys,as_index=False).sum()
        result.to_csv(OUT/(name+'.csv'),index=False)
        print(result.to_string(index=False))
    result = pd.DataFrame(weights)
    result.to_csv(OUT/'policies.csv',index=False)
    print(result.groupby(['task','selected','signal']).agg({'mode':['min','max'],'check':['min','max']}))



def value():
    # Paired one-episode contrast. Same truth and probe stream, no feedback across episodes.
    _,outcomes = read(STORE/'outcomes.zip')
    rows = []
    for line in HOLD:
        for law in LAWS:
            _,out = read(STORE/f'choices_{line}_{law}.zip')
            truth = sub(outcomes,f'{line}_{law}')
            for k in STALLED:
                d = sub(out,str(k))
                idx = d['future']-1024
                for tok in (0,1):
                    world = out['world'][tok].astype(bool)
                    active = np.where(out['state'][tok,:,:,None],truth['active'][idx],truth['coin'])
                    hit = np.where(world[:,None,None],active==d['a'][d['future']],truth['uniform']<d['rate'][tok])
                    points = np.where(hit,1,-3).sum(2)
                    for scene in ('stable','drop32'):
                        signal = out['signal'][SCENES.index(scene),tok]
                        net,cost = {},{}
                        for name in ('always','trust','agent'):
                            i = CASES.index((scene,name))
                            cost[name] = (d['seen'][i,tok]>=0).sum(1)+2*d['buy'][i,tok]+(d['paid'][i,tok]>=0)
                            net[name] = (d['give'][i,tok]*points).sum(1)-.25*cost[name]
                        for sign,z in np.ndindex(2,2):
                            mask = (np.arange(M)>=32)&(world==z)&(signal==sign)
                            rows.append(dict(line=line,run=k,law=law,token=tok,scene=scene,signal=sign,
                                world=z,n=mask.sum(),gain=(net['always']-net['trust'])[mask].sum(),
                                extra=(cost['always']-cost['trust'])[mask].sum(),
                                over_agent=(net['always']-net['agent'])[mask].sum()))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'contrasts.csv',index=False)
    rng = np.random.default_rng(7513)
    ix = rng.integers(len(HOLD),size=(10000,len(HOLD)))
    intervals = []
    for (scene,sign),part in result.groupby(['scene','signal']):
        r = part.groupby('line')[['gain','n']].sum()
        gain,n = r.to_numpy()[ix].sum(1).T
        lo,hi = np.quantile(gain/(128*n),[.025,.975])
        intervals.append(dict(scene=scene,signal=sign,mean=r.gain.sum()/(128*r.n.sum()),
            positive=(r.gain>0).sum(),low=lo,high=hi))
    pd.DataFrame(intervals).to_csv(OUT/'value.csv',index=False)
    for keys in (['scene','signal','world'],['scene','signal']):
        r = result.groupby(keys)[['n','gain','extra','over_agent']].sum()
        print(r.assign(delta=r.gain/(128*r.n),cost=r.extra/r.n).round(6).to_string())


def paired():
    d = pd.read_csv(OUT/'lines.csv').query("run in (661,663,664)")
    rng = np.random.default_rng(7512)
    ix = rng.integers(len(HOLD),size=(10000,len(HOLD)))
    results = []
    for split in ('mixture','drop32','stable'):
        rows = d[d.scene.isin(['stable','drop32'])] if split=='mixture' else d[d.scene==split]
        for metric,scale in [('net',8192),('spend',64),('post_net',4096)]:
            means = rows.groupby(['line','policy'])[metric].mean().unstack()/scale
            for p in means.columns.drop('agent'):
                delta = (means.agent-means[p]).to_numpy()
                lo,hi = np.quantile(delta[ix].mean(1),[.025,.975])
                results.append(dict(split=split,metric=metric,other=p,mean=delta.mean(),
                    positive=(delta>0).sum(),lines=len(means),low=lo,high=hi))
    df = pd.DataFrame(results)
    df.to_csv(OUT/'bootstrap.csv',index=False)
    print(df.query("other in ('old','trust','always')").round(6).to_string(index=False))


if __name__=='__main__':
    behavior()
    value()
    paired()
