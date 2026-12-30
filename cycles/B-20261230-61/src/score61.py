"""External evaluator. Read only the frozen decisions, then disclose physical responses."""
import pandas as pd
from scipy.stats import t as student
from decide61 import (HOLD,STORE,ROOT,bank,net,execute,GROUPS,ARMS,np,ProcessPoolExecutor,filehash)
from run61 import read,test,SPLIT

OUT = ROOT/'results'


def groupdata(data,tag):
    return {k[len(tag)+1:]:v for k,v in data.items() if k.startswith(tag+'_')}


def catalog(b):
    rows = []
    for i,(z,(m,pos)) in enumerate(zip(b['weights'],b['tests'])):
        code,_ = test(z,m,pos)
        assert code>0
        rows.append(dict(seed=b['seed'],split=SPLIT[b['seed']],row=i,index=b['ids'][i],
                    length=m,position=pos,code=code,compatible=int((b['tests'][:,0]!=m).sum())))
    return rows


def evaluate(seed):
    b = bank(seed)
    manifest = catalog(b)
    if seed not in HOLD:
        return manifest,[],[]
    h,data = read(STORE/f'decisions_{seed}.zip')
    assert h['parent']==b['parent'] and h['models']==filehash(STORE/'models.zip')
    records,lines = [],[]
    probes = {}
    for g,tag in enumerate(GROUPS):
        d = groupdata(data,tag)
        paired = g<4
        repeat = 2 if paired else 1
        query = d['query'].repeat(repeat)
        slots = d['slots'].repeat(repeat,0)
        pairs = d['pairs'].repeat(repeat,0)
        active = execute(slots,d['commands'],query)
        n = len(query)
        idx = np.arange(n)
        if paired:
            assert d['obs'][::2].tobytes()==d['obs'][1::2].tobytes()
            assert np.all(active[::2]!=active[1::2])
            assert np.array_equal(d['commands'][::2,-3:],d['commands'][1::2,-3:])
            tokens = slots*3+d['commands']
            assert np.array_equal(np.sort(tokens[::2]),np.sort(tokens[1::2]))
            assert not np.any(d['current'][::2]!=d['current'][1::2])
            assert not np.any(d['counts'][::2]!=d['counts'][1::2])
        tests = np.empty((n,2),dtype='i1')
        for i,objects in enumerate(pairs):
            obj = objects[active[i]]
            for j,key in enumerate(objects):
                if (obj,key) not in probes:
                    probes[obj,key] = test(b['weights'][obj],*b['tests'][key])[0]
                tests[i,j] = probes[obj,key]
        assert np.all((tests>0).sum(1)==1) and np.all(tests[idx,active]>0)
        frame = dict(seed=seed,group=tag,episode=idx,context=idx//repeat,query=query,
                indicator=d['obs'][:,3:].argmax(1),active=active,a_id=b['ids'][pairs[:,0]],
                b_id=b['ids'][pairs[:,1]],a_code=tests[:,0],b_code=tests[:,1],
                read=d['read'].astype(int))
        for arm in ARMS:
            action = d[arm]
            hit = tests[idx,action]>0
            read_access = d['read'] if arm=='policy' else np.full(n,arm!='current')
            price = .1+.1*read_access
            assert np.all(price<=.2)
            frame[arm] = action
            both = changes = np.nan
            if paired:
                both = (hit[::2]&hit[1::2]).sum()
                changes = (action[::2]!=action[1::2]).sum()
            lines.append(dict(seed=seed,group=tag,arm=arm,n=n,hits=hit.sum(),
                  reads=read_access.sum(),accuracy=hit.mean(),recall=read_access.mean(),
                  cost=price.mean(),utility=(hit-price).mean(),pairs=n//2 if paired else 0,
                  both=both,joint=both/(n//2),switch=changes/(n//2)))
        records.append(pd.DataFrame(frame))
    return manifest,records,lines


def report(lines):
    avg = lines.groupby(['group','arm']).agg(lines=('seed','size'),
       **{k:(k,'mean') for k in ('accuracy','recall','cost','utility','joint','switch')},
       **{k:(k,'sum') for k in ('n','hits','reads','pairs')},
       both=('both',lambda x:x.sum(min_count=1))).reset_index()
    avg.to_csv(OUT/'summary.csv',index=False)
    ci = []
    for name in (*GROUPS,'mixture'):
        block = lines[lines.group.isin(['natural','visible'])] if name=='mixture' else lines[lines.group==name]
        for metric in ('accuracy','utility'):
            t = block.pivot_table(index='seed',columns='arm',values=metric)
            for tag in ARMS[1:]:
                v = t.policy-t[tag]
                w = student.ppf(.975,len(v)-1)*v.sem()
                ci.append(dict(group=name,metric=metric,control=tag,n=len(v),
                             delta=v.mean(),low=v.mean()-w,high=v.mean()+w))
    ci = pd.DataFrame(ci)
    ci.to_csv(OUT/'paired.csv',index=False)
    print(avg.query("arm in ['policy','current','force','swap','copy','shuffle','irrelevant']").round(5).to_string(index=False))
    for group in GROUPS[:4]:
        tab = avg[avg.group==group].set_index('arm')
        a = tab.loc['policy']
        win = ci.query("group==@group and metric=='accuracy' and control=='current'").low.item()>0
        ok = a.joint>=.8 and a.accuracy>=.9 and a.accuracy-tab.loc['swap','accuracy']>=.30 and win
        print(group,'criteria',bool(ok))
    natural = avg.query("arm=='policy'").set_index('group')
    print('voluntary',bool(natural.loc['natural','accuracy']>=.9 and
          natural.loc['natural','recall']>=.9 and natural.loc['visible','recall']<=.1))
    print(ci.query("group=='mixture' and metric=='utility' and control in ['force','current']").to_string(index=False))


if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(evaluate,SPLIT))
    pd.DataFrame([r for c,_,_ in results for r in c]).to_csv(OUT/'catalog.csv',index=False)
    episodes = pd.concat([r for _,d,_ in results for r in d],ignore_index=True)
    episodes.to_csv(OUT/'episodes.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    lines = pd.DataFrame([r for _,_,l in results for r in l])
    lines.to_csv(OUT/'lines.csv',index=False)
    report(lines)
