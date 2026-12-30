"""Generate counterfactual paid returns, expose at most two rows per active comparison."""
from design import *
POL=('N','zero','immediate','always','repeat','D20','classic','sum')
def split(p,n,k,s,old=False):
    key=f'b{n}_{k}_'+('old' if old else 'new')+str(s)+'_'
    return {a[len(key):]:v for a,v in p.items() if a.startswith(key)}
def decide(before,fresh,l,p,net):
    ix=np.arange(len(before));c=p['chall'];ask=p['ask']
    pair=np.stack([l,c],1)
    first=before[ix[:,None],pair]
    later=fresh[ix[:,None],pair]
    pooled=np.concatenate([first,later],3)
    # This counterfactual receives its own budget on every row. N only takes the answer when requested.
    post=score(net,features(pooled))
    duplicate=features(first)
    duplicate[...,0]=1/pooled.shape[3]
    fake=score(net,duplicate)
    pay=np.where(ask[:,None],rawtotal(pooled),rawtotal(first))
    pick=lambda v:np.where(v[:,1]>v[:,0],c,l)
    return dict(N=np.where(ask,pick(post),p['immediate']),immediate=p['immediate'],always=pick(post),
                repeat=np.where(ask,pick(fake),p['immediate']),sum=pick(pay),post=post,duplicate=fake)
def process(b):
    z=read(f'bank{b}');p=read(f'plan{b}')
    fresh=data(b,4,40,z['gaps'])
    out=dict(obs=fresh)
    for n in NOBS:
        for k in SIZES:
            key=f'b{n}_{k}_';ids=z[f'ids{n}_{k}']
            a=panel(z['obs'][:,:,:n],ids);v=panel(fresh,ids)
            runner=p[key+'nearest'];l=np.zeros(len(a),int)
            value=rawtotal(a)+rawtotal(v)
            classic=np.where(value[np.arange(len(a)),runner]>0,runner,l)
            for s in SEEDS:
                q=decide(a,v,l,split(p,n,k,s),model(s)[0])
                old=decide(a,v,l,split(p,n,k,s,True),model(s,True)[0])
                q.update(D20=old['N'],D20post=old['post'],zero=l,classic=classic)
                out.update({key+str(s)+'_'+f:t for f,t in q.items()})
    save('duel'+str(b),**out)
    print('fixed',b,flush=True)
if __name__=='__main__':
    for b in BLOCK:process(b)
