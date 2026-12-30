from world import *
import platform,sys,json
def data():
    assert not list(RAW.iterdir())
    (RAW/'runtime.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,machine=platform.machine(),system=platform.system())))
    g=np.random.default_rng(282901)
    for k in range(21):
        batches=[training(g) for _ in range(50)]
        save(f'train_{k:02}',**{key:np.stack([b[key] for b in batches]) for key in batches[0]})
def train(seed):
    w=init(seed)
    first=[a.copy() for a in w]
    opt=Adam(w)
    history=[]
    for k in range(21):
        for batch in load(f'train_{k:02}')['code']:
            loss,d=cost_grad(batch,w)
            history.append((loss,opt.update(d)))
        print(seed,len(history),np.mean(history[-50:],axis=0),flush=True)
    assert len(history)==1050
    save(f'net_{seed}',curve=history,**{f'initial{i}':p for i,p in enumerate(first)},**{f'w{i}':p for i,p in enumerate(w)})
if __name__=='__main__':
    data()
    for s in SEEDS:train(s)
