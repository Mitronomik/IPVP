"""Write the selected challenger to a separate slot, before any new test worlds."""
from net import *
def seen_train():
    seen=excluded()
    for b in (1,2):
        for j in range(16):
            with np.load(f'raw/train{b}_{j:02}.npz') as u:
                for x in u['genes'].reshape(-1,7):
                    y=sig(x)
                    assert y not in seen;seen.add(y)
    return seen
def slots(b,w,obs):
    candidates=rng(b,5).random(obs.shape[:2])
    ix=np.arange(len(obs))
    result=[]
    for s in SEEDS:
        plan=offer(obs,read('A'+str(s)),read('G'+str(s)))
        ok=plan['strict'];alive=ok.any(1)
        plan['random']=np.where(alive,np.where(ok,candidates,-1).argmax(1),plan['lead'])
        permuted=np.zeros(len(obs),bool)
        permuted[alive]=rng(b,6+s).permutation(plan['ask'][alive])
        plan['shuffled']=permuted
        plan['slot']=np.where(plan['ask'],plan['chall'],-1)
        plan['saved']=np.where(plan['ask'][:,None],w[ix,plan['chall']],0.)
        result.append(plan)
    return {k:np.stack([r[k] for r in result]) for k in result[0]}
def main():
    seen=seen_train()
    for b in TEST:
        x=bank(b,48,seen);w,g=compile_all(x)
        arrays,obs=sample(b,2,10,g)
        save(f'screen{b}',genes=x,weights=w,gaps=g,**arrays)
        save(f'plan{b}',**slots(b,w,obs))
        print(b,'slots committed locally',flush=True)
if __name__=='__main__':main()
