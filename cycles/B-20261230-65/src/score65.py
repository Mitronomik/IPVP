"""External scoring only. No target is sent back to any policy."""
import pandas as pd
from scipy.stats import t as student
from train65 import (RUNS,STORE,ROOT,HOLD,LAWS,ROUTES,MODE,OP,BIND,bank,state,
                     filehash,read,sub,np,ProcessPoolExecutor)
from decide65 import GROUPS
from run61 import test
OUT = ROOT/'results'


def outcomes(e):
    n = len(e)
    real = np.stack([state(e,np.full(n,j,dtype='i1')) for j in (0,1)],axis=-1)
    hits = BIND[e]
    labels = dict(same=real,invert=1-real)
    for name,pos in [('first',hits.argmax(1)),('last',e.shape[1]-1-hits[:,::-1].argmax(1))]:
        op = OP[e[np.arange(n)[:,None],pos]]
        labels[name] = np.where(hits.any(1)[:,:,None],(op==2)[:,:,None],np.arange(2)).astype('i1')
    return labels


def probes(b,pairs,cache):
    values = []
    for pair in pairs:
        key = tuple(pair)
        if key not in cache:
            cache[key] = [[test(b['weights'][i],*b['tests'][j])[0] for j in pair] for i in pair]
        values.append(cache[key])
    codes = np.array(values)
    assert np.array_equal(codes>0,np.tile(np.eye(2,dtype=bool),(len(pairs),1,1)))
    return codes


def fit_stats():
    rows,selection = [],[]
    for k in RUNS:
        for law in LAWS:
            _,d = read(STORE/f'fit_{k}_{law}.zip')
            log = sub(d,'trial')
            tries = sum(len(v) for key,v in log.items() if key.endswith('__code'))
            if 'results' in d:
                for width,r,hits in d['results']:
                    selection.append(dict(run=k,law=law,k=width,restart=r,hits=hits,n=2048,
                        selected=int((width,r)==tuple(d['best'][:2]))))
            best = d.get('best',[0,-1,0])
            route = int(d['value_choice'][0])
            # Count opposite outcomes for exactly the same legacy record and question.
            audit = sub(log,'audit')
            key = audit['byte'][:,0].astype(int)*6+2*audit['q']+audit['s']
            truth = np.where(audit['code']>0,audit['a'],1-audit['a'])
            counts = np.bincount(2*key+truth,minlength=768).reshape(-1,2)
            v = d['value_p']
            rows.append(dict(run=k,law=law,old_read=d['read_hits'][0]/2048,
                conflicting_keys=(counts.min(1)>0).sum(),seen_keys=(counts.sum(1)>0).sum(),
                unavoidable=counts.min(1).sum(),searched='best' in d,k=best[0],
                restart=best[1],valid=best[2]/2048 if best[0] else np.nan,
                keep_p=v[0],read_p=v[1],extend_p=v[2] if len(v)>2 else np.nan,
                choice=ROUTES[route],sham=ROUTES[d['sham_choice'][0]],size=1+int(route==2),
                trials=tries))
    pd.DataFrame(selection).to_csv(OUT/'selection.csv',index=False)
    return pd.DataFrame(rows)


def evaluate(line):
    b = bank(line)
    meta,all_data = read(STORE/f'choices_{line}.zip')
    assert b['parent']==meta['bank']
    for name,sha in meta['models'].items():
        assert filehash(STORE/(name+'.zip'))==sha
    rows,labels,cache = [],[],{}
    for tag in GROUPS:
        d = sub(all_data,tag)
        e,q,s,p = [d[k] for k in ('e','q','s','pairs')]
        n = len(e)
        idx = np.arange(n)
        request = idx,q,s
        paired = 'tail' not in d
        physical = probes(b,p,cache)
        for t,label in enumerate(['pre'] if paired else ['pre','post']):
            events = e if t==0 else np.c_[e,d['tail']]
            target = outcomes(events)
            if not paired:
                target['noise'] = d['coin'][t]
            old = sub(all_data,f'{tag}_{label}')
            eq = np.testing.assert_array_equal
            if paired:
                for x in (old['byte'],q,s,p,MODE[e[:,0]]):
                    eq(x[::2],x[1::2])
                y = target[tag][request]
                eq(y[::2],1-y[1::2])
            values = dict(line=line,group=tag,stage=label,episode=idx,q=q,start=s,legacy=old['byte'][:,0],
                        a_id=b['ids'][p[:,0]],b_id=b['ids'][p[:,1]],
                        aa=physical[:,0,0],ab=physical[:,0,1],ba=physical[:,1,0],bb=physical[:,1,1])
            for law in ((tag,) if paired else LAWS):
                y = target[law]
                values[law] = (y.reshape(n,6)@(2**np.arange(6))).astype('u1')
                for k in RUNS:
                    r = sub(all_data,f'{tag}_{law}_{k}_{label}')
                    decisions = dict(keep=old['keep'],**{j:a for j,a in r.items() if j!='aux'})
                    hits = {name:physical[idx[:,None,None],y,a]>0 for name,a in decisions.items()}
                    record = dict(line=line,group=tag,stage=label,law=law,run=k,histories=n,cost=.2,
                        original=(old['keep']==target['same']).mean(),
                        all_queries=hits['agent'].mean(),
                        **{name:h[request].mean() for name,h in hits.items()})
                    if paired:
                        eq(r['read'][::2],r['read'][1::2])
                        a = hits['agent'][request]
                        record.update(both=(a[::2]&a[1::2]).mean(),
                          different=(r['agent'][request][::2]!=r['agent'][request][1::2]).mean(),
                          split=(r['aux'][::2]!=r['aux'][1::2]).mean() if 'aux' in r else 0)
                    rows.append(record)
            labels.append(pd.DataFrame(values))
    return rows,labels


def report(lines,adapt):
    rows = []
    for (run,law,group,stage),x in lines.groupby(['run','law','group','stage'],sort=False):
        a = x.drop(columns=['line','run','law','group','stage']).mean().to_dict()
        a['histories'] = x.histories.sum()
        v = x.agent-x['read']
        delta = student.ppf(.975,len(x)-1)*v.sem()
        rows.append(dict(run=run,law=law,group=group,stage=stage,**a,gain=v.mean(),
                         low=v.mean()-delta,high=v.mean()+delta))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/'summary.csv',index=False)
    decisions = []
    for k in RUNS:
        a = adapt[adapt.run==k].set_index('law')
        s = summary[summary.run==k]
        checks = dict(unchanged=a.loc['same','choice']=='keep',remapped=a.loc['invert','choice']=='read',
                      noise=a.loc['noise','choice']!='extend',old_task=s.original.min()==1,
                      bytes=a['size'].max()<=2,price=s.cost.max()<=.2+1e-12)
        for law in ('first','last'):
            f = s[s.law==law]
            p = f[f.group==law].iloc[0]
            checks[law] = (a.loc[law,'choice']=='extend' and p.agent>=.99 and p.both>=.98
                and p.gain>=.40 and p.agent-p.swap>=.40 and f[f.group=='free64'].agent.min()>=.99)
        checks['main'] = all(checks.values())
        for group in ('free1024','empty'):
            checks[group] = s[(s.law.isin(['first','last']))&(s.group==group)].agent.min()>=.99
        decisions.append(dict(run=k,**checks))
    verdict = pd.DataFrame(decisions)
    verdict.to_csv(OUT/'criteria.csv',index=False)
    print(verdict.to_string(index=False))
    print('Main:',verdict.main.sum(),'/ 5',verdict.main.sum()>=4)
    print(adapt.groupby(['law','choice']).size().to_string())
    print(summary.groupby(['law','group','stage'])[['keep','read','candidate','agent','sham','all_queries','both','swap']].mean().round(5).to_string())


if __name__=='__main__':
    adapt = fit_stats()
    adapt.to_csv(OUT/'adaptation.csv',index=False)
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(evaluate,HOLD))
    lines = pd.DataFrame([r for l,_ in results for r in l])
    lines.to_csv(OUT/'lines.csv',index=False)
    pd.concat([r for _,l in results for r in l],ignore_index=True).to_csv(OUT/'trials.csv.gz',
            index=False,compression=dict(method='gzip',mtime=0))
    report(lines,adapt)
