"""External scoring of previously sealed memories and responses."""
import pandas as pd
from scipy.stats import t as student
from train64 import (ROOT,STORE,RUNS,HOLD,np,read,bank,filehash,state,
                     ProcessPoolExecutor,load,BIND,OP)
from decide64 import GROUPS,unpack
from run61 import test
OUT = ROOT/'results'
PRE = ('main','left','right','stream','swapped','last','sham','only_a')


def outcomes(e,pairs,b,cache):
    n = len(e)
    target = np.stack([state(e,np.full(n,j,dtype='i1')) for j in range(2)],axis=-1)
    code = np.empty((n,3,2,2),dtype='i1')
    for i,pair in enumerate(pairs):
        table = np.empty((2,2),dtype='i1')
        for x,obj in enumerate(pair):
            for y,probe in enumerate(pair):
                if (obj,probe) not in cache:
                    cache[obj,probe] = test(b['weights'][obj],*b['tests'][probe])[0]
                table[x,y] = cache[obj,probe]
        code[i] = table[target[i]]
    assert ((code>0).sum(-1)==1).all()
    assert np.array_equal((code>0).argmax(-1),target)
    return code


def evaluate(line):
    b = bank(line)
    meta,all_data = read(STORE/f'choices_{line}.zip')
    assert b['parent']==meta['bank'] and meta['models']==[filehash(STORE/f'model_{k}.zip') for k in RUNS]
    rows,labels,cache = [],[],{}
    for tag in GROUPS:
        d = unpack(all_data,tag)
        e,q,s,p = [d[k] for k in ('e','query','start','pairs')]
        n,t = e.shape
        idx = np.arange(n)
        pre = outcomes(e,p,b,cache)
        post = outcomes(np.c_[e,d['tail']],p,b,cache)
        before,after = [(x>0).argmax(-1) for x in (pre,post)]
        labels.append(pd.DataFrame(dict(line=line,group=tag,episode=idx.repeat(6),
             slot=np.tile(np.repeat(np.arange(3),2),n),start=np.tile([0,1],3*n),
             asked=((2*q+s)[:,None]==np.arange(6)).astype(int).ravel(),
             a_id=b['ids'][p[:,0]].repeat(6),b_id=b['ids'][p[:,1]].repeat(6),
             pre_a=pre[:,:,:,0].ravel(),pre_b=pre[:,:,:,1].ravel(),
             post_a=post[:,:,:,0].ravel(),post_b=post[:,:,:,1].ravel())))
        if tag=='toggle256':
            original,base = d,before
        if tag=='redirect':
            for key in ('tail','query','start','pairs'):
                assert np.array_equal(original[key],d[key])
            assert ((e[:,:128]!=original['e'][:,:128]).sum(1)==1).all()
            assert np.array_equal(e[:,128:],original['e'][:,128:])
            assert ((base!=before).sum(1)==2).all()
        for i,k in enumerate(RUNS):
            a,c = d['main'][i],d['continued'][i]
            ok1,ok2 = a==before,c==after
            size = d['main_blob'+str(i)].shape[1]
            assert size==d['continued_blob'+str(i)].shape[1]
            equal = np.logical_and.reduce([d[arm][i]==a for arm in ('left','right','stream')])
            same_code = np.logical_and.reduce([d[arm+'_blob'+str(i)]==d['main_blob'+str(i)]
                                                for arm in ('left','right','stream')])
            row = dict(run=k,line=line,group=tag,episodes=n,length=t,checks=n*6,
                **{arm:(d[arm][i]==before).mean() for arm in PRE},
                continued=ok2.mean(),asked_pre=ok1[idx,q,s].mean(),asked_post=ok2[idx,q,s].mean(),
                full=(d['full_before']==before).mean(),full_post=(d['full_after']==after).mean(),
                prior=(d['prior_before']==before).mean(),prior_post=(d['prior_after']==after).mean(),
                errors=int((~ok1).sum()+(~ok2).sum()),
                new_errors=int((~ok1&(d['full_before']==before)).sum()+(~ok2&(d['full_after']==after)).sum()),
                equal_outputs=equal.all((1,2)).mean(),equal_codes=same_code.all(1).mean(),
                raw=t,prior_bytes=d['bytes_before'].mean(),prior_bytes_post=d['bytes_after'].mean(),
                size=size,saving=1-size/d['bytes_before'].mean(),saving_raw=1-size/t,
                all_correct=(ok1&ok2).all((1,2)).mean(),price=.2)
            if tag=='redirect':
                result = original['main'][i]
                row['intervention'] = ((result==base)&ok1&((result!=a)==(base!=before))).all((1,2)).mean()
            rows.append(row)
    return rows,labels


def report(lines):
    avg = []
    for (run,tag),d in lines.groupby(['run','group'],sort=False):
        a = d.drop(columns=['run','line','group']).mean().to_dict()
        for k in ('episodes','checks','errors','new_errors'):
            a[k] = d[k].sum()
        for k,v in [('gain_last',d.main-d['last']),('reduction',d.saving)]:
            delta = student.ppf(.975,len(v)-1)*v.sem()
            a[k],a[k+'_lo'],a[k+'_hi'] = v.mean(),v.mean()-delta,v.mean()+delta
        avg.append(dict(run=run,group=tag,**a))
    frame = pd.DataFrame(avg)
    frame.to_csv(OUT/'summary.csv',index=False)
    models,verdict = [],[]
    for k in RUNS:
        _,d = read(STORE/f'model_{k}.zip')
        for width,r,hits in d['results']:
            models.append(dict(run=k,k=width,restart=r,hits=hits,n=4096,
                selected=int((width,r)==tuple(d['best'][:2]))))
        b = frame[frame.run==k].set_index('group')
        v = b.loc['toggle256']
        pass_main = (d['best'][2]==4096 and min(v.main,v.continued)>=.99 and v.new_errors==0
                     and b.loc['redirect','intervention']>=.99 and v['size']<=2
                     and v.saving>=.9 and v.gain_last>=.25)
        verdict.append(dict(run=k,k=d['best'][0],restart=d['best'][1],valid_hits=d['best'][2],
                   sham_hits=d['sham_score'][0],main=pass_main,
                   **{g:b.loc[g,'new_errors']==0 for g in GROUPS if g!='toggle256'}))
    pd.DataFrame(models).to_csv(OUT/'selection.csv',index=False)
    criteria = pd.DataFrame(verdict)
    criteria.to_csv(OUT/'criteria.csv',index=False)
    print(criteria.to_string(index=False))
    print('Main:',criteria.main.sum(),'/ 5',criteria.main.sum()>=4)
    print(frame.groupby('group').mean(numeric_only=True).T.round(6).to_string())


if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(evaluate,HOLD))
    lines = pd.DataFrame([r for l,_ in results for r in l])
    lines.to_csv(OUT/'lines.csv',index=False)
    pd.concat([r for _,l in results for r in l],ignore_index=True).to_csv(OUT/'trials.csv.gz',
            index=False,compression=dict(method='gzip',mtime=0))
    report(lines)
