from model import *
from pathlib import Path
import sys,time,json,hashlib,os
def run(task,idx,root):
    base=SEEDS[idx]+(0 if task=='b0' else 100000)
    out=Path(root)/f'{task}_{SEEDS[idx]}'
    out.mkdir(exist_ok=False,parents=True)
    env=np.random.default_rng(base+11)
    fun=b0 if task=='b0' else b5
    log=np.empty((STEPS,BATCH),'uint32')
    for j,key in enumerate(['active','replay']+(['blind'] if task=='b5' else [])):
        seed=base+[0,999,999][j]
        net=Net(seed)
        t=time.perf_counter()
        for i in range(STEPS):
            if key=='active':log[i]=fun(net,env)
            elif key=='replay':fun(net,rec=log[i])
            else:b5(net,rec=log[i],blind=True)
            net.step()
            if (i+1)%400==0:
                assert all(np.isfinite(v).all() for v in net.p.values())
                print(task,idx,key,i+1,round(time.perf_counter()-t,1),flush=True)
        if key=='active':np.save(out/'experience.npy',log)
        net.save(out/(key+'.npz'))
        (out/(key+'.json')).write_text(json.dumps(dict(task=task,index=idx,role=key,seed=seed,world=base+11,steps=STEPS,batch=BATCH,seconds=time.perf_counter()-t,status='complete'),indent=2))
    (out/'done').write_text('complete\n')
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'artifacts')
