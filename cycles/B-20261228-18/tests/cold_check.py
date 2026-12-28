"""Reconstruct the first choice, every later action, and the replay under each permutation."""
import io,hashlib,zipfile,json,csv,itertools
from pathlib import Path
import numpy as np
def records(file):
    with open(file) as f:return list(csv.DictReader(f))
def net(w,x):return np.tanh(x@w[:9].reshape(3,3)+w[9:12])@w[12:15]+x@w[15:18]+w[18]
for item in records('audit/cohort.csv'):
    g=int(item['seed']);group=item['group']
    with zipfile.ZipFile(f'artifacts/cold_{g}.zip') as z:
        def array(k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
        actions=array('actions');data=array('events')
        replay=array('replay');actual=array('losses');found=array('found')
        par=array('policy');rank=array('rank');meta=json.loads(z.read('metadata.json'))
        assert meta['parent_sha256']==hashlib.sha256(Path(f'artifacts/split_{g}.zip').read_bytes()).hexdigest()
    with zipfile.ZipFile(f'artifacts/split_{g}.zip') as parent:
        assert np.array_equal(par,np.load(io.BytesIO(parent.read('policy.npy')),allow_pickle=False))
    rng=np.random.default_rng(g+800011)
    keys=np.array(list(itertools.permutations(range(4)))*2,dtype='u1')
    rng.shuffle(keys);assert np.array_equal(keys,rank)
    rng.random((48,48,4));rng.random((48,4))
    values=rng.random((48,96,4));p=np.array([.002,.009,.035,.095])
    assert np.array_equal(values<p[keys][:,None],data[0])
    assert np.array_equal(data[0,:,:48],data[1,:,:48])
    assert np.array_equal(values[:,48:]<p[3-keys][:,None],data[1,:,48:])
    delay=0;free=24
    age=np.zeros((2,2,48,4));count=np.zeros_like(age);time=np.zeros_like(age)
    stale=np.zeros_like(age,bool);turns=[]
    dirty=np.zeros((24,2,48,4),bool)
    perms=np.array([list(r)+[4] for r in itertools.permutations(range(4))])
    for t in range(96):
        age+=1;delay+=1;stale|=data[:,None,:,t];dirty|=data[None,:,:,t]
        act=actions[:,:,:,t]
        if free and net(par[:19],np.array([np.log1p(delay),np.log(free/(96-t)),0]))>0:
            inputs=np.stack([np.log1p(age),np.log1p(80*count/np.maximum(time,1)),np.zeros_like(age)],-1)
            pick=net(par[19:],inputs).argmax(-1)
            assert np.array_equal(pick,act)
            turns.append(t);delay=0;free-=1
        else:assert (act==4).all()
        inspect=act[:,:,:,None]==np.arange(4)
        hit=inspect&stale;count[:,0]+=hit[:,0]
        assert np.array_equal(hit.any(-1),found[:,:,:,t])
        time+=inspect*age;age[inspect]=0;stale[inspect]=False
        assert np.array_equal(stale.sum(-1),actual[:,:,:,t])
        dirty &= perms[:,act[:,0]][:,:,:,None]!=np.arange(4)
        assert np.array_equal(dirty.sum(-1),replay[:,:,:,t])
    assert free==0 and np.array_equal(actions[0,:,:,:48],actions[1,:,:,:48])
    assert np.all(actions[:,:,:,turns[0]]==actions[0,0,0,turns[0]])
    for idx,cond in enumerate(['stable','switch']):
        row,=[r for r in records('results/cold/'+group+'/systems.csv') if r['condition']==cond and int(r['seed'])==g]
        initial=rank[np.arange(48),actions[idx,0,:,turns[0]]]
        current=np.where(idx,3-rank,rank)
        calls=actions[idx,0][:,[t for t in turns if t>=48]]
        share=(np.take_along_axis(current,calls,1)>=2).mean()
        a,b=actual[idx].mean((1,2))/4;c=replay[:,idx].mean()/4
        np.testing.assert_allclose([float(row[k]) for k in ('initial','second_half','live','ignore','replay')],
                                   [(initial>=2).mean(),share,a,b,c],atol=1.e-12,rtol=0)
        assert int(row['pass_all'])==int(share>.5 and a<min(b,c))
    print(g,'cold OK',len(turns),'checks',flush=True)
