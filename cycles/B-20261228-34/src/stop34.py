"""B34B. Learn when to stop from independent pilot outcomes; no exam payoffs at decision time."""
import sys
import numpy as np
from pathlib import Path
from family34 import ROWS,ROOT,Adam,read,save,same,digest,path,summarize,write
from scale34 import LEVELS,KINDS
from method34 import PRICE
ACTIVE=6144*np.array(LEVELS)
COST=.003*(ACTIVE-ACTIVE[0])/(ACTIVE[-1]-ACTIVE[0])
FILE=ROOT/'artifacts/stop.zip'
METHODS=('learned','shuffled','exchange','fixed1','fixed4','fixed16','fixed32')

def extract(d):
    # Reconstruct the two sufficient-statistic matrices, one per hypothesis, using only that prefix.
    stat=d['uniform_stat'].reshape(24,4,61,7)
    norms=[]
    for i in range(24):
        seq=[]
        for j in range(4):
            moment=stat[i,j]
            ridge=moment[:7]+.02*np.trace(moment[:7])*np.eye(7)
            response=np.linalg.solve(ridge,moment[7:34].T).T
            seq.append([np.linalg.norm(response[:6]),np.linalg.norm(response[6:])])
        norms.append(seq)
    p=d['uniform_params'].reshape(24,4,2,43)[:,:,0]
    blocks=[]
    for i,(start,end) in enumerate([(0,6),(14,35)]):
        size=p[:,:,end+7]
        z=p[:,:,start:end]
        v=p[:,:,end:end+7]
        def overlap(a):
            return np.column_stack([np.zeros(len(a)),abs((a[:,1:]*a[:,:-1]).sum(2))])
        blocks.append(np.stack([size*np.sqrt(ACTIVE/7),(size/np.asarray(norms)[:,:,i])**2,
                                overlap(v),overlap(z)],axis=-1))
    inputs=np.concatenate(blocks,axis=2)
    pay=np.unpackbits(d['uniform_feedback'],axis=2).mean(2).reshape(24,4,4)
    exact=d['uniform_expected'].reshape(24,4,4)
    return inputs,pay,exact

def train(rng,obs,target):
    mean=obs.mean(0)
    sd=obs.std(0)+.03
    x=(obs-mean)/sd
    model=dict(w=rng.normal(0,.25,(8,12)),b=np.zeros(12),
               v=rng.normal(0,.18,(12,target.shape[1])),c=np.zeros(target.shape[1]))
    opt=Adam()
    history=[]
    for step in range(160):
        h=np.tanh(x@model['w']+model['b'])
        err=h@model['v']+model['c']-target/.03
        dz=err/len(x)
        dh=(dz@model['v'].T)*(1-h*h)
        opt.step(model,dict(w=x.T@dh+.006*model['w'],b=dh.sum(0),v=h.T@dz+.006*model['v'],c=dz.sum(0)),.012)
        history.append(np.mean(err*err))
    return dict(**model,mean=mean,sd=sd,history=np.array(history))

def evaluate(m,x):
    val=np.tanh(((x-m['mean'])/m['sd'])@m['w']+m['b'])@m['v']+m['c']
    return np.column_stack([np.zeros(len(x)),.03*val])

def fit(x,y):
    # Only training rows enter backward induction. The next stage is bootstrapped on the pilot.
    rng=np.random.default_rng(346)
    models={}
    for j in (3,2,1,0):
        target=y[:,j,2:]-.5-PRICE
        if j<3:
            target=np.column_stack([target,next_value-(COST[j+1]-COST[j])])
        models[j]=train(rng,x[:,j],target)
        next_value=evaluate(models[j],x[:,j]).max(1)
    return models

def choose(models,x,force=None):
    stage=np.zeros(len(x),dtype=np.int8)
    action=np.full(len(x),-1,dtype=np.int8)
    for j in range(4):
        if force is not None and j!=force: continue
        idx=np.flatnonzero(action<0)
        values=evaluate(models[j],x[idx,j])
        k=values.argmax(1) if force is None else values[:,:3].argmax(1)
        ids=idx[k<3]
        stage[ids]=j
        action[ids]=np.array([0,2,3])[k[k<3]]
    assert np.all(action>=0)
    return stage,action

def run():
    assert [i for i,r in enumerate(ROWS) if r['group']=='pilot']==list(range(7))
    files=[path(r,'scale') for r in ROWS]
    panels=[extract(read(p)[1]) for p in files]
    x,y,v=map(np.concatenate,zip(*panels))
    boundary=7*24
    perm=np.random.default_rng(347).permutation(boundary)
    model=fit(x[:boundary],y[:boundary])
    sham=fit(x[:boundary],y[perm])
    choices=[choose(model,x),choose(sham,x),choose(model,x[:,:,[4,5,6,7,0,1,2,3]])]
    choices.extend(choose(model,x,j) for j in range(4))
    data=dict(evidence=x,pay=y,expected=v,perm=perm,decisions=np.array(choices))
    for k,m in [('net',model),('sham',sham)]:
        for j,a in m.items():
            data.update({f'{k}{j}_{key}':item for key,item in a.items()})
    return dict(methods=list(METHODS),sources=[digest(p) for p in files],pilot=boundary,
                levels=ACTIVE.tolist(),cost=COST.tolist()),data

def score(dest):
    meta,d=read(FILE)
    results,detail=[],[]
    for i,r in enumerate(ROWS):
        assert meta['sources'][i]==digest(path(r,'scale'))
        index=np.arange(i*24,i*24+24)
        row=dict(r)
        for k,(st,cmd) in zip(METHODS,d['decisions']):
            j=st[index]
            a=cmd[index]
            take=a!=0
            prob=d['expected'][index,j,a]
            obs=d['pay'][index,j,a]
            net=prob-.5-take*PRICE-COST[j]
            hit=take&(prob-.5>PRICE)
            vals=dict(accepted=take,success=hit,active=ACTIVE[j],net=net,observed=obs,
                      expected=prob,linear=a==2,square=a==3,early=j==0,last=j==3)
            for l,key in enumerate(KINDS):
                for name,val in vals.items():
                    row[k+'_'+key+'_'+name]=val[l::3].mean()
            for name,val in vals.items(): row[k+'_'+name]=val.mean()
            for t in range(24):
                detail.append(dict(**r,mode=KINDS[t%3],rep=t//3,method=k,action=a[t],**{
                    name:float(val[t]) for name,val in vals.items()}))
        for key in METHODS[1:]:
            row['over_'+key]=row['learned_net']-row[key+'_net']
        row['pass']=int(min(row['learned_weakL_success'],row['learned_weakP_success'])>=.5
                        and row['learned_X_accepted']<=.125 and row['learned_active']<.9*ACTIVE[-1]
                        and row['over_shuffled']>=.002)
        results.append(row)
    summarize(results,dest,'stop_')
    write(dest/'stop_episodes.csv',detail)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='score': score(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
    else:
        meta,d=run()
        if mode=='fit': save(FILE,meta,d)
        else: assert mode=='verify'
        saved,arrays=read(FILE)
        assert meta==saved
        same(d,arrays)
        print(digest(FILE),'OK')
