from policy import *
def process(b):
    z=read(f'bank{b}');p=read(f'plan{b}')
    first=gather(z['k'],z['bits'])
    assert np.array_equal(inputs(first)[:,0],p['f'])
    obs=[first];allf=[p['f']];parts=[]
    for j in range(8):
        ar,x=sample(b,31+j,5,z['gaps'])
        parts.append(ar);obs.append(x)
        allf.append(inputs(np.concatenate(obs,axis=3))[:,0])
    F=np.stack(allf)
    V=np.stack([score(read(f'A{s}'),F[...,:33]) for s in SEEDS])
    assert np.allclose(V[:,0],p['p'],atol=1e-14,rtol=0)
    V[:,0]=p['p']
    save(f'evidence{b}',F=F,V=V,**{k:np.stack([t[k] for t in parts]) for k in parts[0]})
    ids=z['ids63'].reshape(-1,63)
    out={}
    for i,s in enumerate(SEEDS):
        for mode in ('N','Greedy'):
            path=route(ids,V[i],F,read(f'G{s}'),mode)
            if mode=='N':assert np.array_equal(path['pick'][:,0],p['first63'][i].ravel())
            cand,X=frames(ids,V[i],F,path)
            preds,decision=schedule(s,cand,X)
            path.update(cand=cand,X=X,preds=preds,decision=decision)
            if mode=='N':path.update(shuffle=np.roll(decision,2))
            out.update({f'{s}_{mode}_{key}':val for key,val in path.items()})
    save(f'lock{b}',**out)
    print(b,len(ids),flush=True)
if __name__=='__main__':
    for b in BLOCK:process(b)
