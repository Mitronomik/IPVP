"""Generate paired trials without access to either world before the first A probe."""
from run41 import ROOT,P39,COHORT,read,save,same,np,model,environment,warm,N,W,T,sys,hashlib,ProcessPoolExecutor

def generate(seed,g,old,net):
    rng=np.random.default_rng([seed,412])
    abc,s,r,worlds=environment(rng,N,g,False)
    a0,y0,m=warm(old,abc[:,0],g,rng)
    u=rng.random((N,T,g))
    tape=(u<.02).astype('int8')+(u<.85).astype('int8')
    ix=np.arange(N)
    a,y=(np.full((N,W+T),-1,'int8') for _ in range(2))
    a[:,:W],y[:,:W]=a0,y0
    f=np.full(N,-1)
    for t in range(int(r.max()+8)):
        h=slice(t,t+W)
        action=model.predict(net,a[:,h],y[:,h],m)[0].argmax(1)
        at=(action==worlds[2,:,t])&(t<r)
        bit=tape[ix,t,action]>(~at).astype('int8')
        a[:,W+t],y[:,W+t]=action,bit
        new=(t>=r)&(t<r+8)&(action==abc[:,0])&(f<0)
        f[new]=t
    # Retain prefix through the selected action. Its bit is replaced in each arm.
    end=np.where(f<0,r+7,f)
    prefix=np.where(np.arange(T)<=end[:,None],a[:,W:]+16*y[:,W:],-1).astype('int8')
    prefix[ix[f>=0],f[f>=0]]%=16
    take=ix[f>=0]
    idx=f[take,None]+1+np.arange(W)
    log=np.full((2,2,2,N,18),-1,'int8')
    for k,target in enumerate((abc[:,0],abc[:,2])):
        for bit in (0,1):
            for cut in (0,1):
                aa=a[take[:,None],idx]
                yy=y[take[:,None],idx]
                yy[:,-1]=bit
                mem=m[take]*(1-cut)
                for j in range(18):
                    choice=model.predict(net,aa,yy,mem)[0].argmax(1)
                    out=tape[take,f[take]+1+j,choice]>(choice!=target[take]).astype('int8')
                    log[k,bit,cut,take,j]=choice+16*out
                    aa=np.column_stack([aa[:,1:],choice.astype('int8')])
                    yy=np.column_stack([yy[:,1:],out.astype('int8')])
    return dict(abc=abc,s=s,r=r,tape=tape,warm_act=a0,warm_y=y0,memory=m,
                prefix=prefix,first=f,log=log)

def run(args):
    row,mode=args
    seed=int(row['seed'])
    parent=ROOT/f'artifacts/reject_{seed}.zip'
    path=ROOT/f'artifacts/matched_{seed}.zip'
    _,weights=read(P39/f'artifacts/clock_{seed}.zip')
    _,net=read(parent)
    old={k:weights[k][0] for k in ('w','b','v','c')}
    meta=dict(row=row,axes=['A/C','0/1','keep/cut','episode','step'],
              parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
    data=generate(seed,int(row['g']),old,net)
    if mode=='collect':
        save(path,meta,data)
    h,d=read(path)
    assert h==meta
    same(data,d)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('collect','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(run,[(row,mode) for row in COHORT]):
            print(report,flush=True)
