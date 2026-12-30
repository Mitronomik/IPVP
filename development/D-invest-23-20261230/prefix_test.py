"""Poison unseen outcomes after each paid prefix. Check decisions through that prefix."""
from policy import *
def main():
    n=0
    for b in BLOCK:
        ev=read(f'evidence{b}');l=read(f'lock{b}');ids=read(f'bank{b}')['ids63'].reshape(-1,63)
        for si,s in enumerate(SEEDS):
            for m in ['N','Greedy']:
                pre=f'{s}_{m}_'
                for t in (0,2,4,6):
                    # Isolate a panel; poison all prefixes beyond its paid visits by bank id.
                    i=(b+s+t)%len(ids);idx=ids[i:i+1]
                    paid=np.zeros(ev['V'].shape[-1],int)
                    np.add.at(paid,idx[0,l[pre+'pick'][i,:t]],1)
                    mask=np.arange(9)[:,None]>paid
                    v=ev['V'][si].copy();f=ev['F'].copy()
                    v[mask]=-1e5;f[mask]=1e5
                    path=route(idx,v,f,read(f'G{s}'),m)
                    assert np.array_equal(path['pick'][0,:t+1],l[pre+'pick'][i,:t+1])
                    c,x=frame(idx,v,f,path,t)
                    assert c[0]==l[pre+'cand'][i,t//2]
                    np.testing.assert_allclose(x[0],l[pre+'X'][i,t//2],atol=1e-14,rtol=0)
                    assert (score(read(f'R{s}_{t}'),x)[0]>0)==(l[pre+'preds'][i,t//2]>0)
                    n+=1
    print(n,'prefix checks OK')
if __name__=='__main__':main()
