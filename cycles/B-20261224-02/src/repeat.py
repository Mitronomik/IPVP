"""Fresh, paired repeats of the B0 and B5a primary contrasts."""
import sys,time,json,zipfile,io,os
from pathlib import Path
here=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(here.parent/'B-20261224'/'src'))
import model as m
import eval as ev
import numpy as np
def save(out,meta,arrays):
    # Atomic publication with exclusive final names.
    name=out.with_suffix('.partial')
    with zipfile.ZipFile(name,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        z.writestr('metadata.json',json.dumps(meta,indent=2))
        for k,a in arrays.items():
            f=io.BytesIO();np.save(f,a,allow_pickle=False);z.writestr(k+'.npy',f.getvalue())
    os.link(name,out);name.unlink()
def run(task,i,root):
    assert task in ('b0','b5') and 0<=i<16
    seed=(1100000 if task=='b0' else 1200000)+101*i
    out=root/f'{task}_{seed}.zip'
    if out.exists():raise FileExistsError(out)
    net=m.Net(seed);rng=np.random.default_rng(seed+11)
    t=time.monotonic();rec=np.empty((m.STEPS,m.BATCH),'uint32')
    fun=m.b0 if task=='b0' else m.b5
    for j in range(m.STEPS):
        rec[j]=fun(net,rng);net.step()
    assert all(np.isfinite(w).all() for w in net.p.values())
    if task=='b0':measures,states=ev.box(net,12)
    else:
        measures,states=ev.control(net)
        assert abs(measures['shuffled']-.65)<1e-10
    save(out,dict(task=task,index=i,seed=seed,env=seed+11,seconds=time.monotonic()-t,metrics=measures),
         {'episodes':rec,**{'weights/'+k:v for k,v in net.p.items()},**{'test/'+k:v for k,v in states.items()}})
    print(out.name,'complete',flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
