"""Paired simulator. Calls B35 for the actual game, retaining only relevant branches."""
from pathlib import Path
import csv,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from learn36 import LOCK,COST,NAMES,lottery,features,train,predict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261229-35/src'))
import run35 as env
import circuit
from apparatus import read,save,same

COHORT=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
ROUTES=['old',*NAMES,'always','random','margin']
def single(x,y,rng):
    # Identical neural branch to B35. No need to fit its extraneous negative controls.
    start=circuit.init(rng)
    weights,_=circuit.fit(x,y,start)
    code,action=circuit.select(x,y,*circuit.hard(weights))
    return dict(code=code[None],action=action[None])

def paired(net,seed,i):
    r,m=divmod(i,6)
    # B35 decide requires five rows. Fill the three unused slots with copies.
    def adapter(x,y,rng):
        return {k:v.repeat(4,axis=0) for k,v in single(x,y,rng).items()}
    original=env.build
    try:
        env.build=adapter
        e=env.episode(net,seed,r,m)
    finally:
        env.build=original
    # Conditional on the world, each deployed policy receives its own future trials.
    rng=np.random.default_rng([seed,r,m,3601])
    choices=e['choice'][[6,5]] # stop, continue
    idx=np.array([0,1,5,6])[choices]
    prob=e['probabilities'][idx]
    later=rng.binomial(256,prob).astype('int16')
    return dict(order=e['order'],axes=e['axes'],direction=e['w'],counts=e['counts'],
                probe=e['probe'],diagnosis=e['diagnosis'][0],old=e['search'][0],
                code=e['code'][0],action=e['action'][0],checks=e['checks'][[4,0]],
                choices=choices,prob=e['probabilities'][[0,1,5,6]],later=later)

def collect(net,seed,lo,hi):
    rows=[paired(net,seed,i) for i in range(lo,hi)]
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}

def learn(seed,sample):
    x=features(sample['probe'],sample['counts'])
    old=sample['old']
    ids=np.flatnonzero(lottery(seed,old))
    returns=sample['later'][ids].sum(2)/4096.-.02*(sample['choices'][ids]!=0)
    reward=returns[:,1]-returns[:,0]-COST
    model=train(seed,x,old,ids,reward)
    return model,dict(audited=ids,feedback=reward)

def policies(model,probe,counts,old,diagnosis):
    prediction=predict(model,features(probe,counts))
    starts=old[:,None]|((prediction>0)&model['adopt'])
    k=int(starts[:,0].sum()-old.sum())
    rejected=np.flatnonzero(~old)
    random=old.astype(float)
    if len(rejected):
        random[rejected]=k/len(rejected)
    margin=old.copy()
    rank=diagnosis[:,1]-diagnosis[:,0]
    margin[rejected[np.argsort(-rank[rejected],kind='stable')[:k]]]=True
    return prediction,np.column_stack([old,starts,np.ones(len(old)),random,margin])

def controller(row):
    _,data=read(env.PREV/('artifacts/choice_'+row['controller']+'.zip'))
    return {k:data['true_'+k] for k in ('w','b','v','c')}

def run(job):
    row,replay=job
    seed=int(row['seed'])
    net=controller(row)
    sample=collect(net,seed,0,LOCK)
    model,log=learn(seed,sample)
    test=collect(net,seed,LOCK,LOCK+96)
    pred,starts=policies(model,*(test[k] for k in ('probe','counts','old','diagnosis')))
    raw={k:np.concatenate([sample[k],test[k]]) for k in sample}
    raw.update(**log,prediction=pred,starts=starts,**{'model_'+k:v for k,v in model.items()})
    dest=ROOT/f'artifacts/refusal_{seed}.zip'
    meta=dict(row=row,modes=env.MODES,policies=ROUTES,learners=NAMES,
              layout='32 train, 16 gate, 16 test repeats, mode varies fastest',version=1)
    if replay:
        m,a=read(dest)
        assert meta==m
        same(raw,a)
    else:
        save(dest,meta,raw)
    return ('EXACT' if replay else 'SAVED')+f' {seed} 384 paired episodes {len(raw)} arrays'

if __name__=='__main__':
    assert sys.argv[1] in ('fit','replay')
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        for report in pool.map(run,[(row,sys.argv[1]=='replay') for row in COHORT]):
            print(report,flush=True)
