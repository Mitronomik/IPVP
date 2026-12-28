"""Recompute 20V treatment flags and readouts with no simulator imports."""
import csv, json, zipfile, io, hashlib
from pathlib import Path
import numpy as np

def rows(file):
    with open(file) as f:
        return list(csv.DictReader(f))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def array(z,key):
    return np.load(io.BytesIO(z.read(key+'.npy')),allow_pickle=False)

def probabilities(z):
    p=np.exp(z.astype(float)-z.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)

def holds(logits,states):
    p=probabilities(logits)
    top=np.sort(p.argsort(1)[:,-2:],1)
    right=(top==np.sort(states,1)).all(1)
    u=p[np.arange(len(p))[:,None],states]
    return right&(u.min(1)>=.2)&(u.sum(1)>=.75)

def decode(p,snap,distractors):
    h=np.zeros((len(snap),32))
    result=[]
    for i,step in enumerate(np.concatenate([snap,2.*distractors-1],axis=1).transpose(1,0,2)):
        x=np.column_stack([step,np.repeat(i<2,len(h))])
        pre=np.column_stack([x,h])@p['mem_g']+p['mem_bg']
        z,r=np.split(1/(1+np.exp(-pre)),2,axis=1)
        c=np.tanh(np.column_stack([x,h*r])@p['mem_c']+p['mem_bc'])
        h=h*(1-z)+c*z
        if i-1 in (0,4,8,16,32):
            result.append(h@p['mem_out']+p['mem_bias'])
    return np.array(result)

cohort=rows('audit/cohort.csv')
flags={(r['seed'],r['model'],int(r['steps'])):r for r in rows('results/variable_flags.csv')}
by={(r['seed'],r['model']):r for r in rows('results/variable_joint.csv')}
for tag in ['pilot','main','replay']:
    lines=Path('audit/var_'+tag+'.log').read_text().splitlines()
    assert sorted(int(x.split()[0]) for x in lines)==[i for i,r in enumerate(cohort) if r['group']==tag or tag=='replay']
    for line in lines:
        i,s,mode,ok,p,c=line.split()
        assert s==cohort[int(i)]['seed'] and ok=='OK' and mode==('verify' if tag=='replay' else 'fit')
        assert p==sha('artifacts/run_'+s+'.zip') and c==sha('artifacts/variable_'+s+'.zip')
bits=np.array([[int(k) for k in format(j,'04b')[::-1]] for j in range(16)])
for r in cohort:
    seed=r['seed']
    with zipfile.ZipFile('artifacts/variable_'+seed+'.zip') as z:
        assert z.testzip() is None
        a={k[:-4]:array(z,k[:-4]) for k in z.namelist() if k.endswith('.npy')}
        info=json.loads(z.read('metadata.json'))
    assert set(a['lengths'])==set(range(9)) and len(a['lengths'])==1600
    with zipfile.ZipFile('artifacts/run_'+seed+'.zip') as z:
        base={k[:-4]:array(z,k[:-4]) for k in z.namelist() if k.startswith('mem_')}
        assert not np.array_equal(array(z,'main_tape'),a['main_tape'])
    ix=np.arange(192)
    truth=np.stack([a['main_a'],a['main_b']],1)
    ids=truth@np.array([1,2,4,8])
    disputed=truth[:,0]!=truth[:,1]
    assert (disputed.sum(1)==2).all()
    for j,name in enumerate(['fixed','variable']):
        full=decode([base,a][j],a['main_snap'],a['main_distract'])
        np.testing.assert_allclose(full,a['main_logits'][5*j:5*j+5],atol=2.e-6,rtol=0)
        passed=[]
        for k,length in enumerate([0,4,8,16,32]):
            idx=5*j+k
            c=a['main_choices'][idx]
            post=probabilities(a['main_posterior'][idx])
            placed=c[0]<16
            target=c[0]%16//4
            def valid(probe):
                return np.mean((probe<16)&disputed[ix,probe%16//4]&(a['main_cal_role'][ix,probe%4]==0))
            use=valid(c[0])
            hit=(post.argmax(-1)==ids).mean((1,2))
            assert max(hit[1],hit[6],hit[8])<=.5
            old=holds(a['main_erased'][idx],ids)
            pair=holds(a['main_logits'][idx],ids)
            other=disputed&~((target[:,None]==np.arange(4))&placed[:,None])
            correct=((post@bits>.5)==truth)
            prop=((correct*other[:,None]).sum(3)/other.sum(1)[:,None]).mean((1,2))
            free,copy=(a['main_hint_choices'][idx]<16).mean((1,2))
            loss=-np.log(post[:,ix[:,None],np.arange(2),ids]).mean((1,2))+.2*(c<16).mean(1)
            need=(placed.mean()>=.8 and (a['stable_choices'][idx,0]<16).mean()<=.2 and
                  copy-free>=.4 and (a['main_no'][idx]<16).mean()<=.2)
            memory=(pair.mean()>=.75 and (pair[:96]&pair[96:]).mean()>=.6 and
                    pair.mean()-old.mean()>=.3 and prop[0]-prop[9]>=.2)
            check=(use>=.75 and hit[0]>=.85 and hit[0]-hit[1]>=.25 and loss[0]<loss[8] and use-valid(c[5])>=.30)
            passed.append(int(need and memory and check))
            rec=flags[seed,name,length]
            assert [int(rec[t]) for t in ['need','memory','check','complete']]==[int(need),int(memory),int(check),passed[-1]]
        assert (int(all(passed[:3])),int(all(passed)))==(int(by[seed,name]['train_range']),int(by[seed,name]['all_five']))
    print(seed,'PASS 10 matched evaluations',flush=True)
print('All 24 variable-delay archives verified')
