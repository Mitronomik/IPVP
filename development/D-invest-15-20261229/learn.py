from common import *
def train(s):
    g=gen(s,3)
    mu=np.zeros(65);sd=np.full(65,.65)
    chan=np.repeat([0,1],80)
    for part in range(3):
        data=[]
        for j in range(part*16,(part+1)*16):
            p=g.normal(mu,sd,(64,65))
            t=np.r_[np.full(64,H),g.integers(16,97,16)]
            k=trials(g.random((80,H,8)),t)
            both=np.tile(k,(2,1))
            actions=rollout(lut(p),both,chan,chan==0)
            reward=units(actions,both)
            score=reward.sum(1)
            elite=np.argsort(-score,kind='stable')[:8]
            data.append(dict(before=mu,sd=sd,params=p,tau=t,k=k,
                        actions=np.packbits(actions,axis=2),reward20=reward,elite=elite))
            mu=.4*mu+.6*p[elite].mean(0)
            sd=np.maximum(.04,.4*sd+.6*p[elite].std(0))
            if j%8==7:print(s,j+1,score.max()/3200,score.mean()/3200,flush=True)
        save(f'learn{s}_{part}',**{key:np.stack([z[key] for z in data]) for key in data[0]})
    save(f'final{s}',params=mu,sd=sd,logits=lut(mu[None])[0])
if __name__=='__main__':
    for s in B:train(s)
