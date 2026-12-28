"""32B. Matched comparison against selection among all previously tried vectors."""
from pathlib import Path
import numpy as np
import sys
from family import path,ROOT,ROWS,load,read,save,same,digest
from method import HABIT,unit,response,synthesize,classify,calibrate,compare,predict
from run32 import A,B,C,D,E,N,world
from score29 import write,summarize


def archive(row): return ROOT/f"artifacts/memory_{row['seed']}.zip"


def trial(seed,rep,mode,base,d,j):
    x,a,h,w,rot,score,observe=world(seed,rep,False,mode,base)
    np.testing.assert_array_equal(w,d['w'][j])
    rng=np.random.default_rng([seed,rep,0,321])
    _,group_seed,_=map(int,rng.integers(1,2**31,size=3))
    scout=unit(rng.normal(size=(B-A,7)))
    random=unit(rng.normal(size=7))
    start=unit(rng.normal(size=7))
    cal=unit(rng.normal(size=(D-C,7)))
    side=rng.permutation(np.arange(E-D)%2).astype(np.int8)
    rng.permutation(np.arange(N-E)%2)
    unseen=unit(rng.normal(size=(N-E,7)))
    np.testing.assert_array_equal(side,d['side'][j])
    np.testing.assert_array_equal(d['scout_bit'][j],observe(A,B,scout))
    np.testing.assert_array_equal(d['calibration'][j],observe(C,D,cal))
    m={k:d['scout_'+k][j] for k in ('W','b','V','c')}
    np.testing.assert_array_equal(synthesize(m,x[A:B],start),d['route'][j])
    np.testing.assert_array_equal(observe(B,C,d['route'][j,-1]),d['designed_bit'][j])
    z=response(m,x[A:B])
    cov=np.cov(z,rowvar=False,ddof=0)
    objective=np.sum((scout@cov)*scout,axis=1)
    idx=int(np.argmax(objective))
    probe=scout[idx]
    y=observe(B,C,probe)
    net,groups=classify(group_seed,x[B:C],a[B:C],y,x[C:])
    table=calibrate(groups[:D-C],cal,d['calibration'][j])
    decision=compare(table,groups[D-C:E-C],side,lambda v:observe(D,E,v),base[-1])
    proposal=unit(table[:,1:])[groups[E-C:]]
    accept=bool(decision['accept']>=.5)
    applied=proposal if accept else HABIT
    probability=predict(table,groups[E-C:],unseen)
    err=np.mean((probability-score(E,N,unseen))**2) if accept else d['pooled_mse'][j]
    oracle_idx=int(np.argmax(abs(scout@w)))
    return dict(**net,**decision,groups=groups,table=table,bit=y,idx=np.array(idx),probe=probe,
                feedback=observe(E,N,applied),replay=np.array(score(E,N,applied).mean()),
                replay_mse=np.array(err),replay_alignment=np.array(abs(probe@w)),
                max_alignment=np.array(abs(scout[oracle_idx]@w)),upper_idx=np.array(oracle_idx),
                original=d['actual'][j],original_alignment=d['alignment'][j],original_mse=d['effective_mse'][j],
                design_objective=np.array(np.var(z@d['route'][j,-1])),best_objective=np.array(objective[idx]))


def run(i):
    row=ROWS[i]
    _,saved=read(path(row))
    d={k[5:]:v for k,v in saved.items() if k.startswith('exam_')}
    ids=np.flatnonzero(d['mode']<2)
    assert len(ids)==16 and np.all(d['search'][ids]==1)
    base=load(i)
    cases=[trial(row['seed'],int(d['rep'][j]),'LP'[d['mode'][j]],base,d,j) for j in ids]
    return dict(**row,main_sha256=digest(path(row)),modes='LP'),dict(mode=d['mode'][ids],rep=d['rep'][ids],
           **{k:np.stack([r[k] for r in cases]) for k in cases[0]})


def summary(row,details):
    meta,d=read(archive(row))
    assert meta['main_sha256']==digest(path(row))
    metrics={k:d[k] for k in ('original','replay','replay_mse','original_mse','original_alignment',
                              'replay_alignment','max_alignment','design_objective','best_objective')}
    metrics.update(adopt=(d['accept']>=.5).astype(int),gain=d['original']-d['replay'],
                   alignment_gain=d['original_alignment']-d['replay_alignment'],
                   reduction=d['replay_mse']-d['original_mse'],
                   beats_upper=(d['original_alignment']>d['max_alignment']).astype(int))
    r=dict(row)
    for k in ('L','P','LP'):
        ids=np.array(['LP'[j] in k for j in d['mode']])
        r.update({k+'_'+key:v[ids].mean() for key,v in metrics.items()})
    for j,k in enumerate(d['mode']):
        details.append(dict(**row,mode='LP'[k],rep=d['rep'][j],index=d['idx'][j],
                            **{key:v[j] for key,v in metrics.items()}))
    return r


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='score':
        dest=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results'
        detail=[]
        summarize([summary(row,detail) for row in ROWS],dest,'memory_')
        write(dest/'memory_episodes.csv',detail)
    else:
        i=int(sys.argv[2])
        file=archive(ROWS[i])
        if mode=='fit': assert not file.exists()
        meta,d=run(i)
        if mode=='fit': save(file,meta,d)
        else: assert mode=='verify'
        stored,arrays=read(file)
        assert meta==stored
        same(d,arrays)
        print(i,ROWS[i]['seed'],digest(file),'OK')
