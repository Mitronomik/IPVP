"""D18. Matched blocks, common fresh tournament. No population values computed here."""
from operators17 import draw,breed,choose,compile_net,check
from common import *
SEEDS=range(401,413)
METHODS='CRBU'
def stream(s,k):return np.random.default_rng([2026122918,s,k])
def maps(g,n):
    t=np.r_[np.full(4*n//5,H),g.integers(16,97,n//5)]
    return t,trials(g.random((n,H,8)),t)
def play(p,k,genes=None):
    z=lut(p)
    if genes is not None:check(z,genes)
    worlds=np.tile(k,(2,1))
    ch=np.repeat([0,1],len(k))
    acts=rollout(z,worlds,ch,ch==0)
    money=units(acts,worlds).astype('i2')
    counts=acts.reshape(len(p),2,len(k),H).sum((2,3))
    rank=np.argsort(-money.sum(1),kind='stable')
    limits=np.array([0,1,4,8,16,32,64,128])*len(k)
    bins=np.searchsorted(limits,counts)
    # First hit at each fixed memory. 129 denotes no scheduled purchase.
    hits=z>0
    gaps=np.where(hits.any(3),hits.argmax(3)+1,H+1).astype('u1')
    return dict(params=p,reward=money,actions=np.packbits(acts,axis=-1),rank=rank.astype('u1'),
                gaps=gaps,bins=bins.astype('u1'))
def search(s,a,worlds,valid,shared_first=None):
    g=stream(s,2);src=stream(s,3);reproduce=stream(s,4)
    mu=np.zeros(65);sd=np.full(65,.65)
    pool=[np.zeros(65)];history=[];x=None
    for n,k in enumerate(worlds):
        extra={}
        if a in 'CR':
            p=g.normal(mu,sd,(64,65))
            extra=dict(before=mu,sd=sd)
        else:
            fresh=draw(src,64)
            if a=='U' or n==0:x=fresh
            else:
                x=breed(reproduce,x[elite])
                x[56:]=fresh[56:]
            p=np.stack(list(map(compile_net,x)))
            extra=dict(genes=x.astype('u1'))
        if n==0 and shared_first is not None:
            assert s==401 and a=='B'
            t={name:shared_first[name][0] for name in ('params','reward','actions','rank','gaps','bins')}
            assert np.array_equal(p,t['params']) and np.array_equal(x,shared_first['genes'][0])
        else:t=play(p,k,x)
        elite=choose(t['rank'],t['bins']) if a=='C' else t['rank'][:8]
        history.append(dict(**t,**extra,elite=elite.astype('u1')))
        pool.append(p[t['rank'][0]])
        if a=='C':
            mu=.4*mu+.6*p[elite].mean(0)
            sd=np.maximum(.04,.4*sd+.6*p[elite].std(0))
    match=play(np.array(pool),valid)
    best=int(match['rank'][0])
    assert match['reward'][best].sum()>=0 and not match['actions'][0].any()
    assert all(np.array_equal(w['gaps'][w['rank'][0]],match['gaps'][j+1]) for j,w in enumerate(history))
    data={name:np.stack([v[name] for v in history]) for name in history[0]}
    data.update({'cup_'+i:v for i,v in match.items()})
    save(a+str(s),**data,selected=best,final=pool[best])
    return pool[best]
def main():
    for s in SEEDS:
        g=stream(s,1)
        ts,worlds=map(np.stack,zip(*(maps(g,80) for _ in range(15))))
        vt,valid=maps(stream(s,5),320)
        save('world'+str(s),tau=ts,k=worlds,vt=vt,valid=valid)
        vectors=[search(s,a,worlds,valid) for a in METHODS]
        print(s,'four tournaments complete',flush=True)
if __name__=='__main__':main()
