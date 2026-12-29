"""Price a single search before the expensive model comparisons."""
from pathlib import Path
import os,sys,hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
SECOND=Path(os.environ.get('IPVP_ROUTING2',HERE.parent/'D-routing-02-20261229'))
sys.path.insert(0,str(SECOND))
from acquire import Window,Switch,rng,suggestions,query,inspect_window,DEV,FIRST
from run_acquire import check_sources,world,library,train_joint,stack,panel
from agent20 import fit_cost,forward_cost

RATES=np.array([0.,.003,.012])
RANK=24*(15*32+32)
EXTRA=RANK+34*64+99*2
MODES=('V','R','J','S','cheap','blind','shuffled','oracle')
OVER=np.array([EXTRA,0,RANK,RANK,RANK,EXTRA,EXTRA,EXTRA])
SERIES=(5100001,5200001,5300001)
LIVES=12
BLOCK=4


def sources():
    check_sources()
    for line in (HERE/'sources.sha256').read_text().splitlines():
        sha,name=line.split('  ')
        assert hashlib.sha256((SECOND/name).read_bytes()).hexdigest()==sha


def prices(words,ids):
    lengths=np.array(list(map(len,words)),int)
    width=4+np.sort(lengths[ids],axis=1)[:,1:].sum(1)
    return np.int32([61*(fit_cost(32,int(w))+forward_cost(16,int(w))) for w in width])


class Value(Switch):
    def fit_values(self,x,y,permutation):
        self.center=x.mean(0)
        self.scale=np.maximum(x.std(0),1e-6)
        features=self.embed(x)
        delta=np.clip(y[:,:1]-y[:,1:],-.1,.1)
        targets=np.column_stack([delta,delta[permutation]])
        reg=20.*np.eye(features.shape[1])
        reg[0,0]=0
        self.weights=np.linalg.solve(features.T@features+reg,features.T@targets)

    def gain(self,vector,menus,control=False):
        head=self.weights[:,2:] if control else self.weights[:,:2]
        g=np.r_[0.,(self.embed(vector[None])@head)[0]]
        same=(np.sort(menus,axis=1)==np.sort(menus[0])).all(1)
        g[same]=0.
        return g


def select(gains,cost,tariff):
    return int(np.argmax(gains-tariff*cost.astype(float)/1e6))


def deploy(words,x,y,ranker,model,tariff):
    if x.shape!=(48,4) or y.shape!=(48,2):
        raise ValueError('Only the observed 48 pairs may be used')
    w=Window(words,x,y)
    ids,features=suggestions(w,ranker)
    gains=model.gain(features,ids)
    cost=prices(words,ids)
    choice=select(gains,cost,tariff)
    g,_,_,actual=w.search(ids[choice].tolist())
    assert actual==cost[choice]
    return choice,g,actual


def restore(z,i):
    from agent20 import Ranker
    ranker=Ranker(int(z['seeds'][i,0]))
    ranker.w=z['joint_weights'][i].copy()
    model=Value(int(z['seeds'][i,1]))
    for key in ('weights','center','scale'):
        setattr(model,key,z[key][i].copy())
    return ranker,model


def train_pool(seed,words,ranker):
    rows,recipe=world(seed,words)
    packed=[]
    vectors=[]
    for _,_,x,y,_ in rows:
        graphs,v,c=inspect_window(words,ranker,x[:48].copy(),y[:48].copy())
        np.testing.assert_array_equal(prices(words,c['ids']),c['costs'])
        loss=query(graphs,(x[48:64].copy(),y[48:64].copy()))
        vectors.append(v)
        packed.append(dict(feedback=loss,**c))
    return np.stack(vectors),dict(**recipe,**stack(packed),perm=rng(seed,921).permutation(120).astype(np.int16))


def exam(seed,words,ranker,model):
    rows,recipe=world(seed,words,True)
    cases=[]
    for _,truth,x,y,target in rows:
        w=Window(words,x[:48].copy(),y[:48].copy())
        ids,vec=suggestions(w,ranker)
        gain=model.gain(vec,ids)
        placebo=model.gain(vec,ids,True)
        cost=prices(words,ids)
        decision=np.int8([[select(gain,cost,rate),0,1,2,cost.argmin(),
                           gain.argmax(),select(placebo,cost,rate)] for rate in RATES])
        # Only the external scorer gets the next inputs, true keys or labels.
        cache={}
        for menu in ids:
            if tuple(menu) not in cache:
                cache[tuple(menu)]=panel(w,menu,truth,x[64:],target)
        scores=stack([cache[tuple(menu)] for menu in ids])
        assert np.array_equal(cost,scores['cost'])
        cases.append(dict(ids=ids,gain=gain,placebo=placebo,decision=decision,**scores))
    return dict(**recipe,**stack(cases))


def life(series,i):
    seeds=[series+1000*i+j for j in (100,201,202,203,204,301,302,303,304)]
    books=[library(k) for k in seeds]
    rows,recipe=world(seeds[0],books[0])
    ranker,initial=train_joint(seeds[0],books[0],((x[:64],y) for _,_,x,y,_ in rows))
    vec,logs=zip(*(train_pool(seeds[j],books[j],ranker) for j in range(1,5)))
    train=stack(logs)
    model=Value(seeds[1])
    perm=(train['perm']+120*np.arange(4)[:,None]).ravel()
    model.fit_values(np.concatenate(vec),np.concatenate(train['feedback']),perm)
    tests=stack([exam(seeds[j],books[j],ranker,model) for j in range(5,9)])
    return dict(seeds=seeds,books=np.array(books),joint_weights=ranker.w,
                center=model.center,scale=model.scale,weights=model.weights,
                **initial,**{'joint_'+k:v for k,v in recipe.items()},
                **{'pool_'+k:v for k,v in train.items()},**tests)
