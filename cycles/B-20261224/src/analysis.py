from model import *
from eval import write,load
from oracles import checks
from pathlib import Path
import math,csv,json,sys
def read(f):
    with open(f) as r:return list(csv.DictReader(r))
def stats(x):
    x=np.array(x,float); m=x.mean();d=x.std(ddof=1)*2.7764451051977987/np.sqrt(5)
    assert len(x)==5
    return dict(mean=m,low=m-d,high=m+d,sd=x.std(ddof=1),min=x.min(),max=x.max(),positive=int(np.sum(x>0)))
def transfer(v):
    take=v['take']
    codes=np.arange(256)
    n=bits(codes,8).sum(1)
    ext0=.8**n*.2**(8-n)
    true=.8**n*.2**(8-n)
    out={}
    for name,ids in [('one',codes[n==8]),('balanced',codes[n==4]),('uniform',codes)]:
        t=take[ids];external=ext0[ids[:,None]^(255-codes)]
        good=(t*true).sum(1).mean(); bad=(t*external).sum(1).mean()
        out[name+'_tpr']=good;out[name+'_false']=bad
        out[name+'_acc']=.65+.075*(good-bad)
        out[name+'_max']=.65+.075*np.maximum(true-external,0).sum(1).mean()
        assert abs(external.sum(1).mean()-1)<1e-12
    assert abs(out['one_acc']-.65)<1e-12
    return out
def paid_check():
    gain=0.; work=[]
    f=lambda p:max(.65,.5+.3*p)
    for k in range(9):
        a,b=.8**k*.2**(8-k),.5**8
        post=a/(a+b);rate=.5+.3*post
        val=rate*f(.8*post/rate)+(1-rate)*f(.2*post/(1-rate))-f(post)
        if val>.01:
            work.append(k); gain+=math.comb(8,k)*.5*(a+b)*(val-.01)
    return dict(k=work,gain=gain)
def joint(seed,x,y):
    rng=np.random.default_rng(900000+seed)
    size=(300000,2)
    a=rng.choice(4096,size=size,p=x['w'])
    b=rng.choice(256,size=size,p=y['maskprob'])
    u=rng.integers(0,256,size)
    c=np.maximum(x['p'][a],1-x['p'][a])
    chat=np.maximum(x['p_est'][a],1-x['p_est'][a])
    k=y['counts'][b]
    lr=1.6**k*.4**(8-k)
    r=.5+.3*lr/(1+lr)
    rhat=np.clip(y['estimated'][u,b],.5,.8)
    d=np.maximum(r-c,0)*.5
    # Compare formula to explicit summation over signals and hidden bits.
    p=x['p'][a]
    obj=np.maximum(r*p,(1-r)*(1-p))+np.maximum((1-r)*p,r*(1-p))
    assert np.max(np.abs((obj-c)*.5-d))<1e-12
    out={};scores={}
    for name,rule in zip(['random','uncertainty','reliability','modules','optimal'],[np.zeros_like(c),-c,r,np.maximum(rhat-chat,0),d]):
        pick=np.where(rule[:,0]==rule[:,1],.5,(rule[:,0]>rule[:,1]).astype(float))
        score=c.mean(1)+d[:,0]*pick+d[:,1]*(1-pick)
        scores[name]=score
        out[name]=score.mean()
        out[name+'_se']=score.std(ddof=1)/math.sqrt(len(score))
    z=scores['modules']-scores['uncertainty']
    out.update(advantage=z.mean(),paired_se=z.std(ddof=1)/math.sqrt(len(z)))
    return out
def main(root):
    res=root/'results';art=root/'artifacts'
    info={'oracles':checks(),'one_extra_probe_oracle':paid_check()}
    for t,n in [('b0',12),('b5',8)]:
        rows=sum([read(res/f'{t}_{s}.csv') for s in SEEDS],[])
        def take(role,metric,w=n):
            return np.array([float(r[metric]) for r in rows if r['role']==role and int(r['window'])==w])
        a={}
        for metric in list(rows[0])[3:]:a[metric]=stats(take('active',metric))
        for r in ['replay','init']+(['blind'] if t=='b5' else []):
            a[r]=stats(take(r,'accuracy'))
            a['vs_'+r]=stats(take('active','accuracy')-take(r,'accuracy'))
        for w in ([8,1] if t=='b0' else [1]):
            a['last'+str(w)]=stats(take('active','accuracy',w))
            a['vs_last'+str(w)]=stats(take('active','accuracy')-take('active','accuracy',w))
        info[t]=a
    rows=sum([read(p/'eval.csv') for p in sorted(art.glob('paid*'))],[])
    for fee in ('.17','.1','.22'):
        info['paid'+fee]={k:stats([float(r[k]) for r in rows if float(r['fee'])==float(fee)]) for k in list(rows[0])[2:]}
    for mode in ['transfer','joint']:
        records=[]
        for s in SEEDS:
            with np.load(res/f'b0_{s}.npz') as x,np.load(res/f'b5_{s}.npz') as y:
                records.append(dict(seed=s,**(transfer(y) if mode=='transfer' else joint(s,x,y))))
        write(res/(mode+'.csv'),records)
        info[mode]={k:stats([v[k] for v in records]) for k in list(records[0])[1:]}
    costs=[]
    for f in sorted(art.glob('*/*.json')):
        with open(f) as fp:r=json.load(fp)
        costs.append({k:r[k] for k in ['task','role','seed','world','steps','batch','seconds','status']})
    write(root/'runs.csv',costs)
    with (res/'summary.json').open('x') as out:json.dump(info,out,indent=2)
    for t,keys in [('b0','accuracy random gain choose_uncertain replay vs_replay match8_choice match8_mass vs_last8'),('b5','accuracy gain replay vs_replay blind match_rule immediate_reverse reverse'),('paid.17','open_rate utility net_gain sensitivity false_positive match'),('transfer','one_acc one_false balanced_tpr balanced_false balanced_acc balanced_max uniform_acc'),('joint','random uncertainty reliability modules optimal advantage paired_se')]:
        print(t)
        for k in keys.split():
            r=info[t][k];print(k,*(round(r[i]*100,5) for i in ('mean','low','high','min','max')),r['positive'])
    print(info['one_extra_probe_oracle'])
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))
