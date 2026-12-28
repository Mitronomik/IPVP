"""Exploratory, after results. Four-state observer with the TRAINING prior."""
from analyze import write
from core import load, SEEDS, np
# States 0,1 slow with B,A. 2,3 fast with B,A.
M=np.array([[ (.99 if i//2==j//2 else .01)*
    ((.09 if j//2 else 0) if i%2!=j%2 else (1-(.09 if j//2 else 0)))
    for j in range(4)] for i in range(4)])
emission=np.array([1.,6.,1.,6.])/7
# Given the current hidden state, predict a mismatch of two unobserved outcomes.
future=np.linalg.matrix_power(M,8)@emission
diff=emission*(1-future)+(1-emission)*future
def filter_path(a,answers,mask):
    state=np.eye(2)[a.astype(int)]
    state=np.tile(state,(1,2))/2
    trace=[]
    for z,b in zip(answers,mask):
        state=state@M
        evidence=np.where(z[:,None],emission,1-emission)
        state*=np.where(b[:,None],evidence,1.)
        state/=state.sum(1,keepdims=True)
        trace.append(np.stack([state@emission,state@diff,state[:,2:].sum(1)],axis=1))
    return np.array(trace)
p=load('paired')
rows=[];order=[]
for s in SEEDS:
    z=load(f'order_{s}')
    d=filter_path(z['a'],z['answer'],z['buy'])
    for j in range(4):
        order.append(dict(seed=s,initial='AABB'[j],order=('blocks','alternate')[j%2],g32_net=z['pred'][31,j,1],
            g32_bayes=d[31,j,1],p_fast=d[31,j,2]))
    policies=load(f'paired_{s}_buy')
    for policy in ['native','period','replay','common']:
        b=policies[policy]
        v=filter_path(p['a'],p['audit'],b)
        g=load(f'paired_{s}_{policy}_g')['x']
        y=load(f'paired_{s}_{policy}_y')['x']
        gap=(g-v[:,:,1])**2
        across=(np.arange(384)%128>=64)&(np.arange(384)%128<120)
        fast=np.tile(p['rate'][across]>.01,(1,384))
        def dis(x):return x[across][fast].mean()-x[across][~fast].mean()
        rows.append(dict(seed=s,policy=policy,share=b.mean(),diff_net=dis(g),diff_observer=dis(v[:,:,1]),
             diff_fast_posterior=dis(v[:,:,2]),rmse_g=np.sqrt(gap[across].mean()),
             cost_observer=np.mean((p['target']-v[:,:,0])**2+.10*b),cost_net=np.mean((p['target']-y)**2+.10*b)))
write('observer',rows)
write('order_observer',order)
