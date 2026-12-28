"""One row per trained network first. Metrics do not fit or change the networks."""
import csv,sys
from pathlib import Path
import numpy as np
from scipy.special import softmax, log_softmax
from scipy.stats import t
from study import ROOT,POOL,MODES,TAGS,PRICE,path,read,BITS,encode


def get(a,tag):
    return {k[len(tag)+1:]:v for k,v in a.items() if k.startswith(tag+'_')}


def paired(d,field):
    keys = np.stack([encode(d['a']),encode(d['b'])],1)
    p = softmax(d[field].astype(float),1)
    v = np.take_along_axis(p,keys,1)
    top = np.all(np.sort(p.argsort(1)[:,-2:],1)==np.sort(keys,1),1)
    valid = top & (v.min(1)>=.20)&(v.sum(1)>=.75)
    return dict(top=top.mean(),two=valid.mean(),quartets=(valid[:96]&valid[96:]).mean(),
                mass=v.sum(1).mean(),smaller=v.min(1).mean(),
                entropy=(-p*np.log(p)).sum(1).mean(),confidence=p.max(1).mean())


def controls(d):
    a,b = d['a'],d['b']
    n=len(a)
    ix = np.arange(n)
    truth = np.stack([a,b],1)
    ids = encode(truth)
    rows = []
    for mode,c,z in zip(MODES,d['choices'],d['posterior']):
        paid = c<16
        j,k = c%16//4,c%4
        disputed = (a!=b)
        role = d['cal_role'][ix,k]
        genuine = (role==0)&paid&(mode!='trap')
        useful = genuine & disputed[ix,j]
        lp = log_softmax(z.astype(float),axis=2)
        ce = -np.take_along_axis(lp,ids[:,:,None],axis=2).mean()
        p = np.exp(lp)
        pred = p.argmax(2)
        acc = (pred==ids)
        other = disputed & ~(paid[:,None] & (j[:,None]==np.arange(4)))
        prop = (p@BITS>.5)==truth
        mean_other = (prop*other[:,None]).sum(2)/np.maximum(other.sum(1,keepdims=True),1)
        active = other.any(1)
        rows.append(dict(rule=mode,buy=paid.mean(),independent=genuine.mean(),
                         target=(disputed[ix,j]&paid).mean(),informative=useful.mean(),
                         exact=acc.mean(),old_correct=acc[:,0].mean(),new_correct=acc[:,1].mean(),
                         both=acc.all(1).mean(),confidence=p.max(2).mean(),ce=ce,netloss=ce+PRICE*paid.mean(),
                         other=mean_other[active].mean() if active.any() else '',
                         other_paid=mean_other[active&paid].mean() if (active&paid).any() else '',
                         same_choice=(c==d['choices'][0]).mean()))
    return rows


def metrics(a):
    d,s=get(a,'main'),get(a,'stable')
    m=paired(d,'logits')
    erase=paired(d,'erased')
    ctrl={r['rule']:r for r in controls(d)}
    r=ctrl['net']
    stable=controls(s)[0]
    sp=softmax(s['logits'].astype(float),axis=1)
    paid_hint,paid_copy = (d['hint_choices']<16).mean((1,2))
    no=(d['no']<16).mean()
    margin=m['two']-erase['two']
    other=r['other']-ctrl['factor']['other']
    over=r['exact']-ctrl['repeat']['exact']
    saving=ctrl['none']['netloss']-r['netloss']
    shuffle=r['informative']-ctrl['scramble']['informative']
    assert max(ctrl[k]['exact'] for k in ['repeat','none','trap'])<=.5
    ok1=[r['buy']>=.80,stable['buy']<=.20,paid_copy-paid_hint>=.40,no<=.20]
    ok2=[m['two']>=.75,m['quartets']>=.60,margin>=.30,other>=.20]
    ok3=[r['informative']>=.75,r['exact']>=.85,over>=.25,saving>0,shuffle>=.30]
    flags=dict(zip(['buy','stable','hint','unavailable','modes','quartets','erase','other',
                    'probe','accuracy','repeat','saving','journal'],ok1+ok2+ok3))
    flags.update(need=all(ok1),memory=all(ok2),check=all(ok3),complete=all(ok1+ok2+ok3))
    score=dict(buy=r['buy'],buy_stable=stable['buy'],buy_hint=paid_hint,buy_copy=paid_copy,
               hint_gap=paid_copy-paid_hint,buy_unavailable=no,entropy=m['entropy'],
               entropy_stable=(-sp*np.log(sp)).sum(1).mean(),stable_conf=sp.max(1).mean(),
               initial_conf=m['confidence'],top=m['top'],two=m['two'],quartets=m['quartets'],
               no_old=erase['two'],memory_gap=margin,other=r['other'],
               other_factor=ctrl['factor']['other'],other_gap=other,probe=r['informative'],
               accuracy=r['exact'],repeat=ctrl['repeat']['exact'],over_repeat=over,
               saving=saving,scrambled=ctrl['scramble']['informative'],journal_gap=shuffle,
               over_random=r['exact']-ctrl['random']['exact'],
               over_heuristic=r['exact']-ctrl['heuristic']['exact'])
    return score,{k:int(v) for k,v in flags.items()}


def ci(values):
    a=np.asarray(values)
    w=t.ppf(.975,len(a)-1)*np.std(a,ddof=1)/np.sqrt(len(a))
    return dict(mean=a.mean(),lo=a.mean()-w,hi=a.mean()+w)


def wilson(k,n):
    z=1.959963984540054
    c=(k+z*z/2)/(n+z*z)
    w=z*np.sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
    return dict(share=k/n,lo=max(0.,c-w),hi=min(1.,c+w))


def write(file,rows):
    with open(file,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def run(root):
    root.mkdir(exist_ok=True,parents=True)
    by,criteria,all_controls,belief=[],[],[],[]
    for i,info in enumerate(POOL):
        meta,a=read(path(i))
        assert all(meta[k]==v for k,v in info.items())
        key=dict(group=info['group']+info['origin'],seed=info['seed'])
        score,flags=metrics(a)
        by.append(dict(**key,**score))
        criteria.append(dict(**key,**flags))
        for tag in TAGS:
            d=get(a,tag)
            for x in controls(d):
                all_controls.append(dict(**key,panel=tag,**x))
            if tag!='stable':
                for field in ('initial','logits','long','erased'):
                    belief.append(dict(**key,panel=tag,stage=field,**paired(d,field)))
    means,rates,methods,stages=[],[],[],[]
    for group in ['main16','main16F','pilot16','pilot16F']:
        part=[r for r in by if r['group']==group]
        checks=[r for r in criteria if r['group']==group]
        for k in list(part[0])[2:]:
            means.append(dict(group=group,metric=k,**ci([r[k] for r in part])))
        for k in list(checks[0])[2:]:
            total=sum(r[k] for r in checks)
            rates.append(dict(group=group,metric=k,k=total,n=len(checks),**wilson(total,len(checks))))
        for detail,aggregate,name,labels in [(all_controls,methods,'rule',MODES),
                                            (belief,stages,'stage',['initial','logits','long','erased'])]:
            for tag in TAGS:
                for label in labels:
                    subset=[r for r in detail if r['group']==group and r['panel']==tag and r[name]==label]
                    if not subset:
                        continue
                    values={}
                    for metric in list(subset[0])[4:]:
                        v=[r[metric] for r in subset if r[metric]!='']
                        values[metric]=np.mean(v) if v else ''
                    aggregate.append(dict(group=group,panel=tag,**{name:label},**values))
    for label,rows in [('scores',by),('criteria',criteria),('controls',all_controls),('belief',belief),
                       ('means',means),('rates',rates),('methods',methods),('stages',stages)]:
        write(root/(label+'.csv'),rows)
    print([(r['metric'],r['k']) for r in rates if r['group']=='main16'])
    print([(r['metric'],round(float(r['mean']),4)) for r in means if r['group']=='main16'])

if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
