"""Fixed exam. The model sees only the proposed cycle and query."""
from learn import *
NETS=['Full','First4','NoScore','NoSource','Rename']
METHODS=NETS+['Swap','D31','Clock10','Always','Never','Rule']
def base31(s,h,d):
    x=np.column_stack(((d.astype(float)+1)/96,F[s,h]/4))
    scores=[]
    for seed in SEEDS:
        with np.load(sibling(31)/('raw/Full%d.npz'%seed)) as old:z=old['path'][-1]
        a=np.tanh(x@z[:576].reshape(18,32)+z[576:608])
        b=np.tanh(a@z[608:1120].reshape(32,16)+z[1120:1136])
        scores.append(b@z[1136:1232].reshape(16,6)+z[1232:])
    return np.array(scores)*128
def inputs(x,name):
    z=x.copy()
    if name=='First4':z=z[:,:,:4]
    if name=='NoScore':z[...,0]=0
    if name=='NoSource':z[...,1]=0
    if name=='Rename':z[...,1:3]*=-1
    return z.reshape(-1,z.shape[-2],4)
def evaluate(u,weights):
    x=features(u);n=len(u['d'])
    pred=[]
    for name in NETS:
        z=inputs(x,name)
        pred.append(np.stack([forward(w,z)[0].reshape(2,n,2)*4 for w in weights]))
    qhat=np.array(pred)
    assert np.isfinite(qhat).all()
    v31=base31(u['s'],u['h'],u['d'])
    full=np.argmax(qhat,axis=-1).astype('i1')
    acts=np.empty((len(METHODS),5,2,n),'i1')
    acts[:len(NETS)]=full
    acts[5]=full[0,:,::-1]
    acts[6]=(v31.argmax(2)>0)[:,None,:]
    acts[7]=(u['d']>=10);acts[8]=1;acts[9]=0
    # Evaluator only: determine what ordinary execution actually reads.
    f=signal(u)
    hit=(f>0)&(u['src']==u['q'][:,None])
    acts[10]=~hit.any(-1)
    first=np.where(hit.any(-1),hit.argmax(-1)+1,0).astype('i1')
    truth=u['bits'][np.arange(n),(u['q']==1).astype(int)]
    answers=np.where((acts==1)|hit.any(-1),truth,1)
    pay2=np.where(answers==truth,8,-8).astype('i1')-3*acts
    return dict(**u,pred=qhat,v31=v31,act=acts,pay2=pay2,first=first)
if __name__=='__main__':
    check('LOCK.sha256')
    W=[unpack(read('fit'+str(i))['path'][-1]) for i in SEEDS]
    for b in BLOCKS:
        z={}
        for panel,(lens,n,k) in PANEL.items():
            r=rng(b,k)
            for L in lens:
                result=evaluate(make(r,n,L,ordered=panel=='Ordered'),W)
                z.update({panel+str(L)+'_'+key:v for key,v in result.items()})
        save(str(b),**z)
        print(b,'stored',flush=True)
