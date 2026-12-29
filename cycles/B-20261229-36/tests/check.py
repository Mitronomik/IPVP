"""Recompute the primary verdict without the scorer. Check masking and B35 parity."""
import csv,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from run36 import COHORT,read,same,learn,env,controller,policies

def rows(path):
    with (root/path).open() as f:
        return list(csv.DictReader(f))

systems=rows('results/systems.csv')
episodes=rows('results/episodes.csv')
assert len(systems)==len(COHORT)==24 and len(episodes)==24*96
assert len(set(r['seed'] for r in COHORT))==24
for index,row in enumerate(COHORT):
    seed=int(row['seed'])
    net=controller(row)
    _,a=read(root/f'artifacts/refusal_{seed}.zip')
    old=a['old']
    assert np.array_equal(old,(a['diagnosis'][:,1]-.02>a['diagnosis'][:,0])&
                         (a['diagnosis'][:,2:].max(1)-.02<=a['diagnosis'][:,0]))
    assert all(np.array_equal(np.sort(r),np.arange(64)) for r in a['order'])
    # Compare against complete original B35 including its four branches.
    for i in [index%6,192+index%6,288+index%6]:
        b=env.episode(net,seed,i//6,i%6)
        for k in ('order','counts','probe'):
            assert np.array_equal(b[k],a[k][i])
        assert np.array_equal(b['code'][0],a['code'][i])
        assert np.array_equal(b['choice'][[6,5]],a['choices'][i])
        assert np.array_equal(b['probabilities'][[0,1,5,6]],a['prob'][i])
    ids=a['audited']
    assert len(set(ids))==len(ids) and 0<=ids.min() and ids.max()<288
    hidden=np.ones(288,bool)
    hidden[ids]=False
    assert not old[:288][hidden].any()
    for block in (slice(192),slice(192,288)):
        assert (~hidden[block]&~old[:288][block]).sum()==(~old[:288][block]).sum()//2
    # Corrupt ALL unobserved trial outcomes and decisions. No effect is allowed.
    sample={k:a[k][:288].copy() for k in ['old','probe','counts','choices','later']}
    sample['later'][hidden]=0
    sample['choices'][hidden]=3
    model,log=learn(seed,sample)
    same(model,{k[6:]:v for k,v in a.items() if k.startswith('model_')})
    for k in log:
        assert np.array_equal(log[k],a[k])
    # Force arbitrary outcomes in the test records, then rederive actions from pre-decision inputs.
    a['later'][288:]=256
    pred,actions=policies(model,*(a[k][288:] for k in ['probe','counts','old','diagnosis']))
    assert np.array_equal(pred,a['prediction']) and np.array_equal(actions,a['starts'])
    assert np.all(actions>=actions[:,:1]) and np.allclose(actions.sum(0)[[1,6,7]],actions[:,1].sum())
    assert np.array_equal(actions[:,0],old[288:]) and actions[:,5].all()
    # Independently derive gate evidence from raw counts and fitted weights.
    y=a['counts'][192:]/256.-1.
    x=np.column_stack([a['probe'][192:]/[512,2048,2048,2048],
                         np.linalg.norm(y,ord=2,axis=(1,2)),np.linalg.norm(y,axis=(1,2))])
    h=np.tanh(((x-model['mean'])/model['std'])@model['w'][0]+model['b'][0])
    pred0=(h@model['v'][0]+model['c'][0])*.025
    sel=ids[(ids>=192)&(~old[ids])]
    sel=sel[pred0[sel-192]>0]
    outcomes=a['later'][sel].sum(2)/4096.-.02*(a['choices'][sel]>0)
    gate=(outcomes[:,1]-outcomes[:,0]-.003).sum()>0
    assert gate==model['adopt'][0]
    extra=(~old[288:])&(pred0[96:]>0)&gate
    assert np.array_equal(old[288:]|extra,actions[:,1])
    successes=0
    gains=[]
    for j in range(96):
        i=288+j
        ep=episodes[index*96+j]
        assert int(ep['seed'])==seed and ep['mode']=='LPTFXM'[j%6] and int(ep['new'])==actions[j,1]
        q=a['prob'][i].mean(1)
        stop,go=a['choices'][i]
        gain=q[go]-q[stop]-.003-.02*(int(go!=0)-int(stop!=0))
        assert abs(float(ep['gain'])-gain)<1e-9
        gains.append(gain)
        if extra[j] and j%6 in (2,3) and go==1 and q[go]>.52 and max(q[2:])<=.52:
            xx=env.CUBE
            code=a['code'][i]
            bit=xx[:,code[1]]
            for d in range(code[0]-1):
                bit=code[7+4*d+2*(bit>0)+(xx[:,code[d+2]]>0)]
            left,right=np.triu_indices(6,1)
            low=np.column_stack([np.ones(64),xx,xx[:,left]*xx[:,right]])
            successes+=1-np.sum((bit@low/64)**2)>.01
    benefit=np.mean(extra*gains)
    random=np.mean(np.array(gains)[~old[288:]])*extra.mean()
    s=systems[index]
    passed=gate and successes>=3 and benefit>0 and benefit>random and extra[4::6].sum()<=2
    assert int(s['passed'])==passed and float(s['rescued'])==successes
    assert abs(float(s['minus_random'])-benefit+random)<1e-9
print('OK 72 full B35 comparisons, 24 masked refits, 2304 test decisions, 24 verdicts')
