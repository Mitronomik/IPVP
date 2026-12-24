"""Cross probe and downstream policies while fixing the simulator history per run."""
import sys,json,time,zipfile,io
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from agency import Net,unpack,batch,save
from score import evaluate
def arr(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def name(i):return root/'artifacts'/f'D_{3200000+101*i}.zip'
def teacher(i):
    with zipfile.ZipFile(name((i+1)%10)) as z:
        net=Net(1)
        net.p={k:arr(z,'active/weights/'+k) for k in net.p}
        # Only the finite table of the frozen network's greedy final choices is needed.
        x,o=unpack(np.arange(64),'D')
        h=net.first(*x)[1]
        return net.last(h,o[0],o[1])[0].argmax(1).astype('uint8')
def retag(source,random_choice,world,table=None,explore=None):
    v=source&63
    if table is None:t=random_choice
    else:t=np.where(explore,random_choice,table[v])
    w=(world>>(3+t))&1
    return (v|(t<<6)|(w<<7)).astype('uint8')
def run(i,dest):
    assert i in range(10)
    path=dest/f'D2_{i}.zip'
    if path.exists():raise FileExistsError(path)
    start=time.monotonic()
    with zipfile.ZipFile(name(i)) as z:
        base=json.loads(z.read('metadata.json'))['seed']
        a=arr(z,'active_log');r=arr(z,'random_log');world=arr(z,'world/receipt')
    assert np.array_equal(a&7,r&7)
    t=(r>>6)&1
    assert np.array_equal(retag(r,t,world),r)
    teach=teacher(i)
    mask=np.random.default_rng(base+29).random(t.shape)<.25
    arrays={'greedy':teach,'explore':mask}
    metrics={}
    for role,log in [('RT',retag(r,t,world,teach,mask)),('AR',retag(a,t,world)),('AT',retag(a,t,world,teach,mask))]:
        assert np.array_equal(log&63,(r if role[0]=='R' else a)&63)
        net=Net(base+2)
        for row in log:
            first,o=unpack(row,'D')
            batch(net,first,'D',obs=o);net.step()
        assert all(np.isfinite(v).all() for v in net.p.values())
        metrics[role],states=evaluate(net,'D')
        arrays[role+'/log']=log
        arrays.update({role+'/weights/'+k:v for k,v in net.p.items()})
        arrays.update({role+'/test/'+k:v for k,v in states.items()})
    save(path,dict(task='D2',index=i,initial=base+2,source=base,teacher=3200000+101*((i+1)%10),
              mask=base+29,seconds=time.monotonic()-start,metrics=metrics),arrays)
    print(path.name,'complete',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
