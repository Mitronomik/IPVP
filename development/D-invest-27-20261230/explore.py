"""Descriptive decomposition after the primary test. Fixed trajectories in common worlds."""
from analyze import *
def sweep(b):
    ans=[];selections=[];payments=[]
    for i,s in enumerate(SEEDS):
        a,coin,y,ref=bundle(b,i)
        w=weights27(s,'Native')
        for downstream in ('Native','Greedy'):
            for selector in ('Native','Border','Random'):
                for k in range(9):
                    mem=state(a);picks=[];rewards=[]
                    for t in range(4):
                        z=predict27(inputs27(a,mem,3-t),w)[0]
                        known=mem[0]>0
                        exploitation=z if downstream=='Native' else np.divide(mem[1],mem[0],out=a.copy(),where=known)
                        if t==0:m=mask(a,top(a))
                        elif t==3:m=mask(a,top(exploitation))
                        else:
                            key={'Native':z,'Border':-abs(a),'Random':coin[:,t]}[selector]
                            m=choose(key,~known,np.full(len(a),k))|choose(exploitation,known,np.full(len(a),8-k))
                            assert ((m&~known).sum(1)==k).all()
                        paid=y[:,t][m]
                        update(mem,m,paid);picks.append(m);rewards.append(paid.reshape(len(a),8))
                    h=np.stack(picks,1);u=np.stack(rewards,1)
                    assert (h.sum(2)==8).all() and np.array_equal(u.ravel(),y[h])
                    if k==0:assert (h[:,1:3]==h[:,:1]).all()
                    if k==8:assert h[:,:3].sum(1).min()==1
                    refpay=np.broadcast_to(ref[:,None],h.shape)[h].reshape(u.shape)
                    hit=~h[:,0]&(ref>0)
                    ans.append(dict(block=b,seed=s,downstream=downstream,selector=selector,k=k,
                        net=avg(u),last=avg(u[:,3]),net_ref=avg(refpay),cover=avg(h.any(1).sum(1)),
                        found=avg((hit&h.any(1)).sum(1)),available=avg(hit.sum(1))))
                    selections.append(h);payments.append(u)
    save('sweep'+str(b),pick=np.packbits(np.stack(selections),axis=-1),paid=np.stack(payments))
    return ans
if __name__=='__main__':
    seal()
    detail=[]
    for b in BLOCK:detail.extend(sweep(b))
    write('sweep_profiles',detail)
    for n,keys in [('sweep',[]),('sweep_blocks',['block']),('sweep_seeds',['seed'])]:
        write(n,group(detail,keys+['downstream','selector','k']))
    tab={(int(r['seed']),int(r['T']),r['method']):r for r in rows('seeds')}
    out=[]
    for s in SEEDS:
        def mean(m,key,T=4):return avg([float(tab[j,T,m][key]) for j in SEEDS if j!=s])
        out.append(dict(excluded=s,horizon=mean('Native','early')-mean('Native','early',2),
                   history=mean('Native','early')-mean('Native','fake'),margin=mean('Native','margin'),
                   vsRandom=mean('Native','net')-mean('Random','net'),
                   vsGreedy=mean('Native','net')-mean('Greedy','net'),vsClosed=mean('Native','net')-mean('Closed','net')))
    write('leave_one_out',out)
    print(len(detail),'profiles',len(detail)*12,'episodes',len(detail)*12*32,'replayed payments')
