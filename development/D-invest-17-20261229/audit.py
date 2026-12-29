"""Saved-run checks. Neither ranking on the exam nor any additional training."""
from learn import *
import json,gzip,hashlib
from math import comb
from fractions import Fraction
def audit_search():
    out=[]
    for s in S:
        db=read('data'+str(s))
        assert np.all(db['tau'][:,:64]==128) and np.all((db['tau'][:,64:]>=16)&(db['tau'][:,64:]<=96))
        assert np.array_equal(read(f'learnA{s}_0')['params'][0],read(f'learnC{s}_0')['params'][0])
        for a in ARMS:
            key=a+str(s);final=read('final'+key)
            mu=np.zeros(65);sd=np.full(65,.65)
            for block in range(4):
                z=read(f'learn{key}_{block}')
                for j in range(4):
                    n=4*block+j
                    acts=np.unpackbits(z['actions'][j],axis=-1).astype(int).reshape(64,2,80,H)
                    counts=acts.sum((2,3))
                    assert np.array_equal(counts,z['counts'][j])
                    pay=(acts*(db['k'][n].astype(int)*5-22)).sum(3)
                    assert np.array_equal(pay.reshape(64,160),z['reward20'][j])
                    gain=pay.sum((1,2))
                    order=sorted(range(64),key=lambda i:(-gain[i],i))
                    assert np.array_equal(order,z['rank'][j])
                    groups=[tuple(sum(m>80*b for b in (0,1,4,8,16,32,64)) for m in r) for r in counts]
                    assert np.array_equal(groups,z['bins'][j])
                    best=order[:8]
                    if a=='C':
                        best=order[:4]
                        for i in order[4:]:
                            if len(best)<8 and all(groups[i]!=groups[jj] for jj in best):best.append(i)
                        best=(best+[i for i in order if i not in best])[:8]
                    assert np.array_equal(best,z['elite'][j])
                    w=z['params'][j]
                    if a!='B':
                        assert np.array_equal(mu,z['before'][j]) and np.array_equal(sd,z['sd'][j])
                        mu=.4*mu+.6*w[best].mean(0);sd=np.maximum(.04,.4*sd+.6*w[best].std(0))
                    else:
                        if n:assert np.array_equal(prev,z['genes'][j,:8])
                        prev=z['genes'][j,best]
                    if n in (0,15):assert np.array_equal(w[order[0]],final['initial' if n==0 else 'params'])
                    out.append(dict(net=key,generation=n+1,best=order[0],mean=gain.mean()/3200,maximum=gain.max()/3200,
                             positive=(gain>0).sum(),selected_positive=(gain[best]>0).sum(),inactive=(counts.sum(1)==0).sum(),
                             elite_inactive=(counts[best].sum(1)==0).sum(),distinct=len(set(groups)),elite_classes=len({groups[i] for i in best})))
            if a!='B':assert np.array_equal(mu,final['mean'])
    return out
def forward(v):
    # Independent row calculation on the six coordinates.
    x=[]
    for flag in (1,-1):
        for i in range(10):
            for j in range(10):
                for age in range(33):
                    x.append([i!=9,(i-4)/4 if i<9 else 0,j!=9,(j-4)/4 if j<9 else 0,age/32,flag])
    hidden=np.tanh(np.array(x)@v[:48].reshape(6,8)+v[48:56])
    return ((hidden@v[56:64]+v[64])>0).reshape(2,100,33)
def expectation(decisions):
    # Simultaneous floating check for all fixed dates, using probability of each scheduled event.
    gap=np.min(np.where(decisions[0],np.arange(1,34),129),axis=1)
    times=np.array([128,*range(16,97)])
    flow=np.zeros((H,10,len(times)))
    if gap[99]<=H:flow[gap[99]-1,9]=1
    pmf=np.array([[comb(8,k)*p**k*(1-p)**(8-k) for k in range(9)] for p in [.5,.7]])
    for t,state in enumerate(flow):
        prob=pmf[(times<=t).astype(int)].T
        for i in np.flatnonzero(state.sum(1)):
            for k in range(9):
                nt=t+gap[10*k+i]
                if nt<H:flow[nt,k]+=state[i]*prob[k]
    return (flow.sum(1)*np.where(np.arange(H)[:,None]>=times,.3,-.1)).sum(0)
def audit_exam():
    with gzip.open('raw/rational.json.gz','rt') as f:proof=json.load(f)
    d=read('episodes')
    digest=hashlib.sha256(b''.join(read('final'+key)['params'].astype('<f8').tobytes() for key in sorted(proof))).hexdigest()
    assert digest==json.load(open('results/dates.json'))['digest']
    dates=d['dates'].tolist()
    assert dates==[128]+[ls[int(digest[j*8:j*8+8],16)%len(ls)] for j,ls in enumerate([[t for t in range(a,b) if t not in (24,32,56,64,88)] for a,b in [(16,41),(41,65),(65,89)]])]
    dec={};err=0.
    for key,rec in proof.items():
        z=read('final'+key)
        v=forward(z['params'])
        assert np.array_equal(v,z['logits']>0)
        dec[key]=v
        exact=[float(Fraction(*map(int,rec['params']['by_date'][str(t)][0]))) for t in [128,*range(16,97)]]
        err=max(err,float(max(abs(expectation(v)-exact))))
        assert err<1e-10
    scores={}
    for t in dates:
        acts=read('actions'+str(t));pays=read('gain'+str(t))
        k=np.column_stack([d['noise'][:,:t],d['restored'][:,t:]]).astype(int)
        for policy in acts:
            actions=np.unpackbits(acts[policy],axis=-1).astype(bool)
            gain=(actions*(k*5-22)).sum(1)
            assert np.array_equal(gain,pays[policy])
            scores[policy]=scores.get(policy,0)+int(gain.sum())*(12 if t==128 else 1)
            if '_' not in policy:continue
            key,mode=policy.split('_')
            prev=np.full(len(k),9);old=prev.copy();last=np.full(len(k),-1)
            for j in range(H):
                b=dec[key][int(mode=='sealed'),10*prev+old,np.minimum(32,j-last-1)]
                assert np.array_equal(b,actions[:,j])
                last[b]=j
                if mode=='open':
                    old[b]=prev[b];prev[b]=k[b,j]
    for r in rows('summary'):assert abs(float(r['weighted'])-scores[r['policy']]/(15*2048*20))<1e-12
    print('Dates, signs, all neural exam choices and all payoffs OK. Maximum open expectation deviation',err)
if __name__=='__main__':
    data=audit_search()
    print(len(data),'generations checked. Matched initial draws, archived training returns, ranks, selection, final linkage OK')
    audit_exam()
    write('generations',data)
