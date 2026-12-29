"""40A. Interventions do not feed back into the real trajectory."""
from run40 import (ROOT,PARENT,COHORT,SCENES,N,W,read,save,same,np,model,warm,sys,
                   ProcessPoolExecutor,hashlib)
T2=90
MODES=['actual','off','full','frozen','positive']
POINTS=['s6','r3','r9']

def simulate(seed,g,old,net):
    rng=np.random.default_rng([seed,402])
    abc=rng.random((N,g)).argsort(1)[:,:3].astype('int8')
    s=rng.integers(11,17,N)
    r=s+rng.integers(45,61,N)
    a0,y0,m=warm(old,abc[:,0],g,rng)
    u=rng.random((N,T2,g))
    tape=(u<.02).astype('int8')+(u<.85).astype('int8')
    data=dict(abc=abc,s=s,r=r,warm_act=a0,warm_y=y0,memory=m,tape=tape)
    ix=np.arange(N)
    for k,name in enumerate(SCENES[:3]):
        a,y=a0.copy(),y0.copy()
        log=np.empty((N,T2),'uint8')
        record=np.full((N,3,5),-1,'int8')
        gates=np.zeros((N,3,2))
        ref=np.zeros_like(m)
        for t in range(T2):
            f,q,_=model.predict(net,a,y,m)
            action=(f+5*q*m).argmax(1)
            boundary=(s==t)|(r==t)
            ref[boundary]=q[boundary]
            for j,point in enumerate([s+6,r+3,r+9]):
                take=np.flatnonzero(t==point)
                if not len(take):
                    continue
                x,b,mem=a[take],y[take].copy(),m[take]
                b[:,-3:]=1
                ff,qq,_=model.predict(net,x,b,mem)
                z=f[take]
                record[take,j]=np.column_stack([action[take],z.argmax(1),
                    (z+5*mem).argmax(1),(z+5*ref[take]*mem).argmax(1),
                    (ff+5*qq*mem).argmax(1)])
                pos=take,abc[take,0]
                gates[take,j]=np.column_stack([q[pos],ref[pos]])
            loc=np.where(t<s,abc[:,0],np.where(t<r,abc[:,1],abc[:,k]))
            out=tape[ix,t,action]>(action!=loc).astype('int8')
            log[:,t]=action+16*out
            a=np.column_stack([a[:,1:],action.astype('int8')])
            y=np.column_stack([y[:,1:],out.astype('int8')])
        assert record.min()>=0 and record.max()<g
        data['log_'+name.lower()]=log
        data['probe_'+name.lower()]=record
        data['gate_'+name.lower()]=gates
    return data

def job(args):
    row,mode=args
    seed=int(row['seed'])
    parent=ROOT/f'artifacts/memory_{seed}.zip'
    path=ROOT/f'artifacts/probe_{seed}.zip'
    _,arr=read(PARENT/f'artifacts/clock_{seed}.zip')
    _,params=read(parent)
    old={k:arr[k][0] for k in ('w','b','v','c')}
    net={k:params[k] for k in ('u','b','v','d')}
    meta=dict(row=row,modes=MODES,points=POINTS,parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
    d=simulate(seed,int(row['g']),old,net)
    if mode=='collect':
        save(path,meta,d)
    h,data=read(path)
    assert h==meta
    same(d,data)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('collect','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in COHORT]):
            print(report,flush=True)
