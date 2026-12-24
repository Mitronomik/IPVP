"""Preserve original optimizer state, paired simulator and the withheld set."""
from pathlib import Path
import numpy as np
import sys,time,zipfile,json,io
here=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(here/'src'))
from experiment import Agent,WINDOW,N,CHECKS,episode,batch,code,bits,snap,save
from evaluate import load
def arr(z,k):
    return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def restore(base):
    models=[]
    with zipfile.ZipFile(here/'artifacts'/f'initial_{base}.zip') as z:
        for j,role in enumerate(['agent','observer']):
            net=load(z,'final',role,Agent(base+2*j))
            for k,sub in [('g',net.g),('p',net.p)]:
                sub.i=2100
                for field in ('m','s'):
                    for name in sub.p:getattr(sub,field)[name]=arr(z,f'adam/{role}/{k}/{field}/{name}')
            models.append(net)
    return models
def packed(x,c,obs):
    gate,a,y,t,w=obs
    return (code(x)+(gate<<6)+((code(c)*(gate==2))<<8)+(code(a)<<13)+(y<<18)+(t<<19)+(w<<20)).astype('uint32')
def read(row,n,l):
    v=row.astype(int)
    return bits(v,n),bits(v>>8,l),((v>>6)&3,bits(v>>13,l),(v>>18)&1,(v>>19)&1,(v>>20)&1)
def stream(base,variant):
    rng=np.random.default_rng(base+12)
    ext=np.random.default_rng(base+33)
    for j in range(2400):
        x,c,r,d=episode(rng,j)
        if 'longer' in variant:
            c=np.concatenate([c,ext.integers(2,size=(2,N))])
            e=ext.random((2,N))<.35
            b=ext.integers(2,size=(2,N))
            d=(d[0],(np.concatenate([d[1][0],e]),np.concatenate([d[1][1],b])),d[2])
        if 'greedy' in variant:
            for mask,choice in d:mask[:]=False
        yield j,x,c,r,d

def run(i,variant):
    assert i in range(10) and variant in ('changed','greedy','longer','longer_greedy')
    base=4100000+101*i
    path=here/'secondary'/'artifacts'/f'{variant}_{base}.zip'
    if path.exists():raise FileExistsError(path)
    nets=restore(base)
    arrays={};lengths=[];logs=[];receipt=[]
    start=time.monotonic()
    for j,x,c,r,d in stream(base,variant):
        o,_=batch(nets[0],x,c,simulation=(2,r,d))
        log=packed(x,c,o)
        logs.append(log);lengths.append(len(c));receipt.append(r)
        xx,cc,oo=read(log,len(x),len(c))
        batch(nets[1],xx,cc,observed=oo)
        for net in nets:net.step()
        if j+1 in CHECKS[:-1]:snap(nets,str(j+1),arrays)
    snap(nets,'final',arrays)
    if variant=='changed':
        with zipfile.ZipFile(here/'artifacts'/f'changed_{base}.zip') as z:
            for k,v in arrays.items():assert arr(z,k).tobytes()==v.tobytes()
        print('restored optimizer check OK',flush=True)
        return
    assert all(np.isfinite(v).all() for v in arrays.values())
    arrays.update(log=np.stack(logs),receipt=np.stack(receipt),lengths=np.array(lengths,'uint8'))
    save(path,dict(base=base,stage=variant,seed=base+12,extra=base+33,delay=2,steps=2400,batch=N,seconds=time.monotonic()-start),arrays)
    print(path.name,'complete',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
