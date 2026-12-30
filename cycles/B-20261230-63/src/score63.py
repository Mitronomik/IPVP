"""Score frozen decisions on the B60 weights. Reconstruct retention from deletion traces."""
import pandas as pd
from scipy.stats import t as student
from train63 import (RUNS,STORE,ROOT,HOLD,OP,MODE,BIND,SLOT,WIDE,EVENT,np,bank,
                     read,world,policy,filehash,ProcessPoolExecutor)
from decide63 import unpack,GROUPS,ARMS,surviving
from run61 import test
OUT = ROOT/'results'


def evaluate(line):
    b = bank(line)
    meta,arrays = read(STORE/f'choices_{line}.zip')
    assert meta['bank']==b['parent'] and meta['models']==[filehash(STORE/f'model_{k}.zip') for k in RUNS]
    probes,rows,labels = {},[],[]
    for tag in GROUPS:
        d = unpack(arrays,tag)
        e,q,p = d['events'],d['query'],d['pairs']
        n,t = e.shape
        idx = np.arange(n)
        state = world(e)
        code = np.empty((n,3,2),dtype='i1')
        for i,pair in enumerate(p):
            for j,obj in enumerate(pair[state[i]]):
                for a,trial in enumerate(pair):
                    if (obj,trial) not in probes:
                        probes[obj,trial] = test(b['weights'][obj],*b['tests'][trial])[0]
                    code[i,j,a] = probes[obj,trial]
        valid = code>0
        assert (valid.sum(2)==1).all() and np.array_equal(valid.argmax(2),state)
        labels.append(pd.DataFrame(dict(line=line,group=tag,episode=idx.repeat(3),
            slot=np.tile(np.arange(3),n),queried=(q[:,None]==np.arange(3)).ravel().astype(int),
            mode=MODE[e[:,0]].repeat(3),a_id=b['ids'][p[:,0]].repeat(3),b_id=b['ids'][p[:,1]].repeat(3),
            state=state.ravel(),a_code=code[:,:,0].ravel(),b_code=code[:,:,1].ravel())))
        addresses = (SLOT+MODE*(OP==2))%3
        applies = ((np.arange(3)-addresses[:,None])%3<=WIDE[:,None])
        assert np.array_equal(applies,BIND)
        live = surviving(e,applies&(OP[:,None]!=2))
        stale = applies[e]&~live
        if tag=='partial':
            a = SLOT[e[:,0]]
            bslot = (a+1)%3
            assert np.array_equal(e[::2,1:],e[1::2,1:])
            assert (state[::2,a[::2]]==state[1::2,a[1::2]]).all()
            assert (state[::2,bslot[::2]]!=state[1::2,bslot[1::2]]).all()
        for i,k in enumerate(RUNS):
            g = policy(k)['agent']
            kept = surviving(e,g)
            size = d['size'+str(i)]
            assert np.array_equal(kept.sum((1,2))+6,size)
            peak = d['peak'+str(i)]
            assert (size<=peak).all()
            actions = dict(agent=d['agent'+str(i)],full=d['full'],external=d['external'],
                clear=d['clear'],sham=d['sham'][i],zero=d['zero'][i],recent=d['recent'][i])
            ok = {key:np.take_along_axis(valid,v[:,:,None],axis=2)[:,:,0] for key,v in actions.items()}
            row = dict(line=line,group=tag,run=k,histories=n,answers=3*n,
                asked=ok['agent'][idx,q].mean(),asked_full=ok['full'][idx,q].mean(),
                new_errors=int((~ok['agent']&ok['full']).sum()),different=int((ok['agent']!=ok['full']).sum()),
                live=int(live.sum()),kept_live=int((live&kept).sum()),stale=int(stale.sum()),
                removed=int((stale&~kept).sum()),raw=t,full_bytes=6+applies[e].sum((1,2)).mean(),
                final=size.mean(),mean_bytes=d['total'+str(i)].mean()/t,peak=peak.mean(),
                max_peak=peak.max(),max_final=size.max(),smaller=(size<t).mean(),
                zero_bytes=6+surviving(e,policy(k)['zero']).sum((1,2)).mean(),
                sham_bytes=6+surviving(e,policy(k)['sham']).sum((1,2)).mean(),
                cost=.2,**{arm:ok[arm].mean() for arm in ARMS})
            if tag=='partial':
                good = ok['agent'][idx,a]&ok['agent'][idx,bslot]
                row.update(joint=(good[::2]&good[1::2]).mean(),
                    first_removed=(~kept[idx,0,a]).mean(),second_kept=kept[idx,0,bslot].mean(),
                    old_value=ok['agent'][idx,bslot].mean(),recent_old=ok['recent'][idx,bslot].mean())
            rows.append(row)
    return rows,labels


def report(lines):
    avg = []
    for (run,tag),d in lines.groupby(['run','group'],sort=False):
        a = d.drop(columns=['run','line','group']).mean().to_dict()
        for key in ('new_errors','different','live','kept_live','stale','removed','histories','answers'):
            a[key] = d[key].sum()
        for key in ('max_peak','max_final'):
            a[key] = d[key].max()
        a['retention'] = a['kept_live']/a['live']
        a['forget'] = a['removed']/a['stale'] if a['stale'] else np.nan
        for key,v in [('saving',1-d.final/d.raw),('accuracy_diff',d.agent-d.full),
                      ('gain_recent',d.agent-d.recent)]:
            w = student.ppf(.975,len(v)-1)*v.sem()
            a[key],a[key+'_lo'],a[key+'_hi'] = v.mean(),v.mean()-w,v.mean()+w
        ok = a['agent']>=.99 and a['new_errors']==0 and a['retention']>=.99
        if tag!='switches':
            ok = ok and a['forget']>=.95
        if tag.startswith('free'):
            ok = ok and a['saving']>=.50
        if tag=='partial':
            ok = ok and a['joint']>=.99 and a['old_value']-a['recent_old']>=.30
        a['passed'] = ok if tag!='switches' else a['new_errors']==0
        avg.append(dict(run=run,group=tag,**a))
    frame = pd.DataFrame(avg)
    frame.to_csv(OUT/'summary.csv',index=False)
    criteria = frame.pivot(index='run',columns='group',values='passed')
    criteria['main'] = criteria.free64&criteria.partial
    criteria.to_csv(OUT/'criteria.csv')
    print(criteria.to_string())
    print('Main:',criteria.main.sum(),'/ 5',criteria.main.sum()>=4)
    print(frame.groupby('group').mean(numeric_only=True).T.round(6).to_string())


def sweep():
    rows,summary = [],[]
    for k in RUNS:
        _,d = read(STORE/f'model_{k}.zip')
        gaps = d['main'][:,:,0]-d['main'][:,:,1]
        safe = BIND&(OP[:,None]!=2)
        for i,j in np.ndindex(safe.shape):
            rows.append(dict(run=k,event=i,queue=j,mode=MODE[i],slot=SLOT[i],wide=WIDE[i],
                command=OP[i],keep=d['main'][i,j,0],erase=d['main'][i,j,1],gap=gaps[i,j],
                safe=int(safe[i,j]),chosen=int(gaps[i,j]<=.05)))
        for threshold in (0,.001,.005,.01,.02,.05,.10,.15,.20,.30):
            erase = gaps<=threshold
            summary.append(dict(run=k,threshold=threshold,max_safe=gaps[safe].max(),
                min_unsafe=gaps[~safe].min(),false_drop=int((erase&~safe).sum()),
                missed=int((~erase&safe).sum()),deleted=int(erase.sum())))
    pd.DataFrame(rows).to_csv(OUT/'gates.csv',index=False)
    table = pd.DataFrame(summary)
    table.to_csv(OUT/'sweep.csv',index=False)
    print(table.groupby('threshold')[['false_drop','missed','deleted']].sum().to_string())


if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(evaluate,HOLD))
    lines = pd.DataFrame([r for l,_ in results for r in l])
    lines.to_csv(OUT/'lines.csv',index=False)
    pd.concat([r for _,l in results for r in l],ignore_index=True).to_csv(OUT/'trials.csv.gz',
            index=False,compression=dict(method='gzip',mtime=0))
    report(lines)
    sweep()
