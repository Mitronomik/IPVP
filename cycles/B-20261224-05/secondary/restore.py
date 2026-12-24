"""Blackout followed by matched restored and still-disconnected worlds."""
import numpy as np
from pathlib import Path
import copy,sys,zipfile,time
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from learn import Net,LOW,HIGH,N,H,STEPS,sample_world,decode_world,train_batch,save
from evaluate import array
SHOTS={'outage':[60,240],'back':[30,120,240,480],'off':[30,120,240,480]}

def start(seed):
    net=Net(seed)
    with zipfile.ZipFile(root/'artifacts'/f'search_{seed}.zip') as z:
        w=array(z,'receipt');logs=array(z,'active_log')
        for r,v in zip(w,logs):
            train_batch(net,np.where(decode_world(r)[-1],HIGH,LOW),tape=v);net.step()
        for k,v in net.p.items():
            assert v.tobytes()==array(z,f'active/{STEPS}/{k}').tobytes()
    return net

def inputs(seed,stage):
    rng=np.random.default_rng(seed+(21 if stage=='outage' else 22))
    for j in range(max(SHOTS[stage])):
        w,u=sample_world(rng)
        # Clear free readings and expensive slots. Clear device identity only when offline.
        w=w&np.uint32(8191-16)
        if stage!='back':w=w&np.uint32(8191-12)
        yield w,u

def phase(net,stage,seed,data):
    fees=np.full((H,N),LOW)
    logs=[];receipts=[]
    for j,(w,u) in enumerate(inputs(seed,stage)):
        goal,z,s,g,a,h=decode_world(w)
        assert not g.any() and not h.any()
        log=train_batch(net,fees,world=(goal,z,s,g,a,u))[0]
        net.step()
        logs.append(log);receipts.append(w)
        if j+1 in SHOTS[stage]:
            for k,v in net.p.items():
                assert np.isfinite(v).all()
                data[f'{stage}/{j+1}/{k}']=v.copy()
    data[stage+'/log']=np.stack(logs)
    data[stage+'/receipt']=np.stack(receipts)
def run(i):
    assert i in range(12)
    seed=5100000+i*101
    path=root/'secondary'/'artifacts'/f'recovery_{seed}.zip'
    if path.exists():raise FileExistsError(path)
    t0=time.monotonic()
    net=start(seed)
    data={}
    for attr in ['m','s']:
        for k,v in getattr(net,attr).items():data[f'start/{attr}/{k}']=v.copy()
    phase(net,'outage',seed,data)
    phase(copy.deepcopy(net),'back',seed,data)
    phase(net,'off',seed,data)
    save(path,dict(index=i,seed=seed,outage=seed+21,continuations=seed+22,
                   seconds=time.monotonic()-t0,checkpoints=SHOTS),data)
    print(path.name,'complete',flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
