"""21R frozen continuation on fresh panels. 21N shuffles future readings within stage."""
import hashlib,sys
from pathlib import Path
import numpy as np
from world import extra_pairs,panel
from study import (ROOT,POOL,K,read,save,same,path,sub,fit_reader,fit_chooser,
                   effects,evaluate)
from metrics import identify,actions,decision,estimates,summarize,key_for,write,ci

LENGTHS=[6,12,24,48]
TAGS=['common','separate']


def output(i):
    return ROOT/f"artifacts/more_{POOL[i]['seed']}.zip"


def negative(seed,a,f):
    both={}
    data=[]
    for j,key in enumerate(['stage2','stage3']):
        r=sub(a,key)
        perm=np.random.default_rng(seed+500200+100*j).permutation(len(r['later']))
        both[key+'_order']=perm.astype('u2')
        data.append((effects(f,r['pairs']),r['reading'],r['later'][perm]))
    w,loss=fit_reader(seed,*data[0])
    q,q_loss=fit_chooser(seed,*data[1],w)
    both.update(reader_loss=loss,choice_loss=q_loss)
    for k,m in [('reader',w),('choice',q)]:
        both.update({k+'_'+key:v for key,v in m.items()})
    return w,q,both


def run(i,mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    file=output(i)
    if mode=='fit':
        assert not file.exists()
    info=POOL[i]
    seed=info['seed']
    meta,a=read(path(i))
    f,w,q=[sub(a,k) for k in ('effect','reader','choice')]
    altw,altq,arrays=negative(seed,a,f)
    arrays.update(average=a['average'])
    for tag,g in zip(TAGS,[3,1]):
        d=panel(seed+500000,g)
        d['tape']=extra_pairs(seed,d['line'],49,500100)
        arrays.update({tag+'_'+key:v for key,v in d.items()})
        cases=[]
        for length in LENGTHS:
            x=d['tape'][...,:length,:]
            result=evaluate(d,f,w,q,x)
            if tag=='common':
                alt=evaluate(d,f,altw,altq,x)
                assert np.array_equal(result['p'],alt['p'])
                result.update(alt_ports=alt['ports'][0],alt_answer=alt['answer'][0])
            cases.append(result)
        for key in cases[0]:
            arrays[tag+'_'+key]=np.stack([r[key] for r in cases])
    assert np.array_equal(arrays['common_tape'][...,0],arrays['separate_tape'][...,0])
    source=hashlib.sha256(path(i).read_bytes()).hexdigest()
    m=dict(**info,source=source,rules=meta['rules'],panels=TAGS,lengths=LENGTHS)
    if mode=='fit':
        save(file,m,arrays)
    z,b=read(file)
    assert m==z
    same(arrays,b)
    print(i,seed,mode,'OK',source,hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)


def view(a,tag,j):
    d=sub(a,tag)
    for k in ['p','ports','answer','critic','utility','alt_ports','alt_answer']:
        if k in d:
            d[k]=d[k][j]
    return d


def derive(root):
    by,flags,detail,policy=[],[],[],[]
    for i,info in enumerate(POOL):
        meta,a=read(output(i))
        key=key_for(info)
        for j,length in enumerate(LENGTHS):
            here=dict(**key,pairs=length)
            d=view(a,'common',j)
            n=view(a,'separate',j)
            avg=a['average'][0]
            full,apart=identify(d,avg),identify(n,avg)
            controls=actions(d)
            s,c=decision(full,apart,controls)
            by.append(dict(**here,**s))
            flags.append(dict(**here,**c))
            for name,r in controls.items():
                policy.append(dict(**here,rule=name,**r))
            # The oracle mask here is diagnostic only. It never feeds back into the learner.
            mask=lambda data: identify({**data,'p':data['p']*(data['line'][:,None,:]>=0)},avg)
            no_noise=mask(d)
            no_noise_sep=mask(n)
            picked=d['alt_ports']
            source=((d['line']==picked[:,None]).sum(1)>1).mean()
            success=(d['alt_answer']==d['truth']).mean()
            detail.append(dict(**here,noise_link=apart['false_decoy'],
                          exact_masked=no_noise['exact'],false_masked=no_noise_sep['alarm'],
                          false_excess=apart['alarm']-no_noise_sep['alarm'],
                          null_choice=source,null_accuracy=success,
                          choice_gap=s['right_action']-source,accuracy_gap=s['accuracy']-success))
    means,rates=estimates(by,flags,['group','pairs'])
    diagnostic=[]
    diff=[]
    for group in dict.fromkeys(r['group'] for r in by):
        base=[r for r in by if r['group']==group and r['pairs']==6]
        for length in LENGTHS:
            part=[r for r in detail if r['group']==group and r['pairs']==length]
            for k in list(part[0])[3:]:
                diagnostic.append(dict(group=group,pairs=length,metric=k,**ci([r[k] for r in part])))
            fresh=[r for r in by if r['group']==group and r['pairs']==length]
            for k in ['group_exact','false_alarm','right_action','accuracy']:
                assert all(x['seed']==y['seed'] for x,y in zip(fresh,base))
                diff.append(dict(group=group,pairs=length,metric=k,
                                 **ci([x[k]-y[k] for x,y in zip(fresh,base)])))
    for name,rows in [('scores',by),('flags',flags),('means',means),('rates',rates),
                      ('mask_and_null',detail),('diagnostic',diagnostic),('delta',diff),
                      ('actions',policy),('methods',summarize(policy,['group','pairs','rule']))]:
        write(root/('repeat_'+name+'.csv'),rows)
    print([(r['pairs'],r['metric'],r['k']) for r in rates if r['group']=='main16' and r['metric'] in
           ['cause','truth','intervention','all_pass']])

if __name__=='__main__':
    if sys.argv[1]=='tables':
        derive(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
    else:
        run(int(sys.argv[1]),sys.argv[2])
