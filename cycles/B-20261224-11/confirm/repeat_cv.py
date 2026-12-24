"""Fresh C/V comparison. Run under confirm/ in its own interpreter."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'method'))
from compare import *
def seed(i):
    assert i in range(16)
    return 11300000+101*i
task.seed=seed
task.ARMS=ARMS=('C','V')

def fit(i):
    g=seed(i)
    rng=np.random.default_rng(g+11)
    team=[Agent(g),Value(g)]
    out={}
    for tag,obj in zip(ARMS,team):
        obj.snapshot(out,tag+'/0')
        for k,v in obj.p.items():assert np.array_equal(v,team[0].p[k])
    items=np.empty((STEPS,BATCH),'<u2')
    log=np.zeros((len(ARMS),STEPS,BATCH),'uint8')
    balance=np.empty_like(log,dtype='int8')
    trace=np.empty((len(ARMS),STEPS))
    dig=hashlib.sha256()
    for j in range(STEPS):
        rec,z,c=sample(rng)
        items[j]=rec
        dig.update(z.astype('<f4').tobytes());dig.update(c.astype('<f4').tobytes())
        trialdata=unpack(rec,z)
        for k,(name,obj) in enumerate(zip(ARMS,team)):
            log[k,j],balance[k,j],trace[k,j]=obj.episode(*trialdata,c,name)
            obj.step()
            if j+1 in (STEPS//2,STEPS):obj.snapshot(out,name+'/'+str(j+1))
    out.update(stimuli=items,actions=log,terminal=balance,objective=trace)
    return out,dig.hexdigest()
def run(i,mode):
    assert i in range(16) and mode in ('fit','verify')
    g=seed(i)
    path=Path(f'artifacts/learn_{g}.zip');test=Path(f'artifacts/trial_{g}.zip')
    start=time.monotonic()
    def verify(z,data):
        assert z.testzip() is None
        assert sorted(z.namelist())==sorted(['metadata.json']+[k+'.npy' for k in data])
        for k,v in data.items():
            ref=get(z,k)
            assert v.dtype==ref.dtype and v.shape==ref.shape and v.tobytes()==ref.tobytes(),(i,k)
    if mode=='fit':assert not path.exists() and not test.exists()
    data,digest=fit(i)
    if mode=='fit':
        record(path,dict(seed=g,arms=ARMS,index=i,train=g+11,steps=STEPS,batch=BATCH,epsilon=EPS,
            sigma=SIGMA[1:].tolist(),price=TRAIN_PRICE.tolist(),noise_coins_sha256=digest,
            seconds=time.monotonic()-start),data)
    with zipfile.ZipFile(path) as z:
        verify(z,data)
        assert json.loads(z.read('metadata.json'))['noise_coins_sha256']==digest
        obs=trial(i,z)
    if mode=='fit':
        record(test,dict(seed=g,index=i,env=g+21,arms=ARMS,sigma=SIGMA.tolist(),price=PRICE.tolist(),
            actions=['selected','direct','true_read','false_read'],main=[2,2],repeats=32),obs)
    with zipfile.ZipFile(test) as z:verify(z,obs)
    print(g,mode,'C,V exact array match',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
