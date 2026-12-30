"""Access fresh evidence only via a two-row duel for the corresponding policy."""
from net import *
def decide(b,before,after,weights,plan):
    result=[];ix=np.arange(len(before))
    for j,s in enumerate(SEEDS):
        net=read('A'+str(s))
        p={k:v[j] for k,v in plan.items()}
        lead=p['lead'];c=p['chall'];ask=p['ask'];im=p['immediate'];active=p['strict'].any(1)
        assert np.array_equal(p['slot'][ask],c[ask]) and np.all(p['slot'][~ask]==-1)
        assert np.array_equal(p['saved'][ask],weights[ix[ask],c[ask]])
        def duel(ch,selection,rep=False,classic=False):
            chosen=im.copy() if not classic else lead.copy()
            prob=np.full((len(ix),2),np.nan)
            if selection.any():
                t=ix[selection];who=np.stack([lead[t],ch[t]],1)
                a=before[t[:,None],who]
                new=np.tile(a,(1,1,1,4,1,1)) if rep else after[t[:,None],who]
                pool=np.concatenate([a,new],3)
                f=rawtotal(pool) if classic else score(net,features(pool))
                prob[t]=f
                chosen[t]=who[np.arange(len(t)),(f[:,1]>f[:,0]).astype(int)]
            return chosen,prob
        native,post=duel(np.where(ask,p['slot'],lead),ask)
        out=dict(N=native,post=post,leader=lead,immediate=im)
        for label,ch,sel in [('repeat',c,ask),('runner',p['runner'],ask),('random',p['random'],ask),
                             ('always',c,active),('shuffle',c,p['shuffled']),('classic',p['runner'],active)]:
            out[label],out[label+'_post']=duel(ch,sel,label=='repeat',label=='classic')
        result.append(out)
    return {k:np.stack([r[k] for r in result]) for k in result[0]}
def main():
    for b in TEST:
        initial=read(f'screen{b}');p=read(f'plan{b}')
        ar,after=sample(b,3,40,initial['gaps'])
        before=gather(initial['k'],initial['bits'])
        save(f'duel{b}',**ar,**decide(b,before,after,initial['weights'],p))
        print(b,'decisions completed',flush=True)
if __name__=='__main__':main()
