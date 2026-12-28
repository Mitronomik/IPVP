"""Prespecified endpoints. Scores formed within network, then aggregated over networks."""
from pathlib import Path
import sys,csv
import numpy as np
from scipy.stats import t
from study import PANELS,GROUP,N,K,POOL,ROOT,RULES,read,path,sub


def identify(d,avg):
    link=d['line'][:,None,:]==np.arange(K)[None,:,None]
    drive=link.sum(2).argmax(1)
    group=link.sum(2).max(1)>1
    ix=np.arange(N)
    p=d['p']
    guessed=p>.70
    many=guessed.sum(2)>1
    one=(many.sum(1)==1)
    right=one&many[ix,drive]
    correct=right&(guessed[ix,drive]==link[ix,drive]).all(1)
    actual=d['tape'][...,-1,0]!=d['tape'][...,-1,1]
    brier=((actual-p)**2).mean()
    base=((actual-avg)**2).mean()
    return dict(exact=correct.mean() if group.all() else (~many.any(1)).mean(),
                alarm=many.any(1).mean(),unique=one.mean(),source=right.mean() if group.all() else 0.,
                false_decoy=(guessed&(d['line'][:,None,:]<0)).any((1,2)).mean(),
                edges=(link==guessed).all((1,2)).mean(),
                brier=brier,base=base,reduction=1-brier/base)


def actions(d):
    link=d['line'][:,None,:]==np.arange(K)[None,:,None]
    count=link.sum(2)
    ix=np.arange(N)
    out={}
    for name,pick,guess in zip(RULES,d['ports'],d['answer']):
        active=(pick<K)&(name!='sham')
        port=(pick+1)%K if name=='miswired' else pick%K
        target=d['truth']^(name=='mirror')
        ok=guess==target
        out[name]=dict(source=(active&(count[ix,port]>1)).mean(),
                       number=np.mean(active*count[ix,port]),accuracy=ok.mean(),
                       correct_start=ok[:,0].mean(),false_start=ok[:,1].mean(),
                       both=ok.all(1).mean(),same=(guess[:,0]==guess[:,1]).mean())
    assert out['sham']['accuracy']==out['before']['accuracy']==.5
    assert out['renamed']==out['net']
    assert out['mirror']['accuracy']+out['net']['accuracy']==1
    return out


def decision(common,separate,rules):
    net=rules['net']
    s=dict(group_exact=common['exact'],false_alarm=separate['alarm'],brier_gain=common['reduction'],
           right_action=net['source'],shift_gap=net['source']-rules['scramble']['source'],
           accuracy=net['accuracy'],rescue=net['false_start'],
           over_sham=net['accuracy']-rules['sham']['accuracy'],
           over_random=net['accuracy']-rules['random']['accuracy'],
           over_single=net['accuracy']-rules['singleton']['accuracy'],
           over_rule=net['accuracy']-rules['rule']['accuracy'],
           over_majority=net['accuracy']-rules['majority']['accuracy'])
    test=[s['group_exact']>=.75,s['false_alarm']<=.20,s['brier_gain']>=.25,
          s['right_action']>=.80,s['shift_gap']>=.4,s['accuracy']>=.8,s['rescue']>=.75,
          s['over_sham']>=.25,s['over_random']>=.1,s['over_single']>=.04]
    passed=dict(zip(list(s)[:10],map(int,test)))
    passed.update(cause=int(all(test[:3])),intervention=int(all(test[3:5])),
                  truth=int(all(test[5:])),all_pass=int(all(test)))
    return s,passed


def ci(xs):
    a=np.asarray(xs)
    w=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return dict(mean=a.mean(),lo=a.mean()-w,hi=a.mean()+w)


def wilson(k,n):
    z=1.959963984540054
    c=(k+z*z/2)/(n+z*z)
    w=z*np.sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
    return dict(share=k/n,lo=max(0.,c-w),hi=min(1.,c+w))


def write(file,rows):
    with open(file,'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows,keys):
    out=[]
    for label in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        part=[r for r in rows if tuple(r[k] for k in keys)==label]
        out.append(dict(zip(keys,label),**{k:np.mean([r[k] for r in part])
                            for k in rows[0] if k not in keys and k!='seed'}))
    return out


def estimates(scores,flags,keys):
    means,rates=[],[]
    for label in dict.fromkeys(tuple(r[k] for k in keys) for r in scores):
        for rows,target in ((scores,means),(flags,rates)):
            part=[r for r in rows if tuple(r[k] for k in keys)==label]
            for k in rows[0]:
                if k in keys or k=='seed':
                    continue
                x=[r[k] for r in part]
                info=ci(x) if target is means else dict(k=sum(x),n=len(x),**wilson(sum(x),len(x)))
                target.append(dict(zip(keys,label),metric=k,**info))
    return means,rates


def key_for(info):
    return dict(group=info['group']+info['origin'],seed=info['seed'])


def derive(root):
    root.mkdir(exist_ok=True,parents=True)
    by,flags,profiles,methods=[],[],[],[]
    for i,info in enumerate(POOL):
        m,a=read(path(i))
        assert all(m[k]==v for k,v in info.items())
        key=key_for(info)
        measure={}
        controls={}
        for tag in PANELS:
            d=sub(a,tag)
            measure[tag]=identify(d,a['average'][0])
            controls[tag]=actions(d)
            profiles.append(dict(**key,panel=tag,**measure[tag]))
            for name,r in controls[tag].items():
                methods.append(dict(**key,panel=tag,rule=name,**r))
        score,ok=decision(measure['common'],measure['separate'],controls['common'])
        by.append(dict(**key,**score))
        flags.append(dict(**key,**ok))
    means,rates=estimates(by,flags,['group'])
    for name,rows in [('scores',by),('flags',flags),('profiles',profiles),('actions',methods),
                      ('methods',summarize(methods,['group','panel','rule'])),
                      ('detection',summarize(profiles,['group','panel'])),('means',means),('rates',rates)]:
        write(root/(name+'.csv'),rows)
    print([(r['metric'],r['k']) for r in rates if r['group']=='main16'])
    print([(r['metric'],round(float(r['mean']),4)) for r in means if r['group']=='main16'])

if __name__=='__main__':
    derive(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
