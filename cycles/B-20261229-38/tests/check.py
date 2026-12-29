"""Reconstruct B38 exposures, paired responses and pass criteria outside the scorer."""
from pathlib import Path
import sys,csv
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from world38 import read,COHORT,parents,panel
from policy38 import play,tune,POINTS

def records(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

systems=records('results/systems.csv')
assert len(systems)==len(COHORT)==len(set(r['seed'] for r in COHORT))==24
for s,row in zip(systems,COHORT):
    seed=int(row['seed'])
    assert int(s['seed'])==seed==int(row['parent'])+1000000
    m,a=read(root/f'artifacts/pause_{seed}.zip')
    actions=a['act']
    assert actions.shape==(10,1408,48) and np.isin(actions,[0,1,2]).all()
    assert ((actions!=2).sum(2)<=20).all()
    assert np.array_equal(actions[4],np.tile(actions[0,:128],(11,1)))
    assert np.all(actions[1,:,:20]!=2) and np.all(actions[1,:,20:]==2)
    assert (actions[2]==2).all() and ((actions[3]!=2).sum(1)==20).all()
    # Check B35 choices and membership without importing the scoring pipeline.
    ids=a['jobs']
    assert np.isin(ids[:,:,0,:]%6,[4]).all()
    assert np.isin(ids[:,:,1,0]%6,[0,1,4]).all() and np.isin(ids[:,:,1,1]%6,[2,3,4]).all()
    assert not a['cases_old'][ids[:,:,:,1]].any()
    assert not a['cases_choices'][ids[:,:,:,1],0].any()
    base=np.arange(1408)%128
    scene=np.arange(1408)//128
    clock=np.arange(1,49)
    productive=np.zeros((1408,48),bool)
    productive[:,:6]=True
    productive[scene==5]=True
    productive[scene==6]=False
    for j,start in enumerate((19,25,31,37)):
        productive[scene==j+1,start-1:]=True
        productive[scene==j+7,start-1:start+2]=True
    truth=np.zeros_like(actions,dtype=float)
    sampled=np.zeros_like(truth)
    for k,act in enumerate(actions):
        i,j=np.where(act<2)
        arm=act[i,j]
        w=(base[i],j,productive[i,j].astype(int),arm)
        case=ids[w]
        go=(arm==1)|a['cases_old'][case]
        choice=a['cases_choices'][case,go.astype(int)]
        truth[k,i,j]=np.where(choice==0,0,a['cases_prob'][case,choice].mean(1)-.52)-.006
        sampled[k,i,j]=np.where(choice==0,0,a['wins'][w]/2048.-.52)-.006
    assert np.allclose(truth.sum(2),a['expected'],atol=1.e-12,rtol=0.)
    assert np.allclose(sampled.sum(2),a['realized'],atol=1.e-12,rtol=0.)
    # Unchosen observations cannot influence the network even when replaced.
    chosen=actions[0]
    masked=np.full((1408,48,2),-10.,dtype=float)
    i,j=np.where(chosen<2)
    masked[i,j,chosen[i,j]]=sampled[0,i,j]
    def net(k):
        return {key:a[key][k] for key in ('w','b','v','c')}
    assert np.array_equal(play(net(a['selection'].argmax()),masked)[0],chosen)
    _,held=parents(row)
    validation=panel(held,np.random.default_rng([seed,381]),64,True)[0]
    assert np.array_equal(tune(validation)[1],a['rulescores'])
    assert np.array_equal(np.array([play(net(k),validation)[2].sum(1).mean() for k in range(5)]),a['selection'])
    assert int(s['step'])==POINTS[a['selection'].argmax()]
    stop=[]
    for ac in chosen[:128]:
        pause=False
        for start in range(6,15):
            if (ac[start:start+4]==2).all() and (ac[:start]!=2).sum()<20:
                pause=True
        stop.append(pause and (ac[:6]!=2).sum()>=2)
    reserve,extra,success=[],[],[]
    for k,start in enumerate((18,24,30,36)):
        for idx in range(128):
            b=(k+1)*128+idx
            assert np.array_equal(chosen[b,:start+1],chosen[idx,:start+1])
            slots=slice(start,start+6)
            num=(chosen[b,slots]!=2).sum()
            extra.append(num-(chosen[idx,slots]!=2).sum())
            reserve.append(20-(chosen[b,:start]!=2).sum())
            success.append(stop[idx] and num>=3 and max(truth[0,b,slots])>0)
    value=truth[:,:640].sum(-1).mean(1)
    passed=(np.mean(stop)>=.70 and np.mean(reserve)>=9 and
            20-(chosen[:128]!=2).sum(1).mean()>=4 and
            (chosen[640:768]!=2).sum(1).mean()>=15 and
            np.mean(success)>=.60 and np.mean(extra)>=1.5 and value[0]>max(value[[1,3,4]]))
    assert int(s['passed'])==passed
    assert abs(float(s['timely'])-np.mean(success))<1e-9 and abs(float(s['extra'])-np.mean(extra))<1e-9
print('OK 24 verdicts and model selections; 337920 trajectories; 16220160 decisions; 12288 paired changes; unseen outcomes masked')
