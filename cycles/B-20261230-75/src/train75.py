"""Optimise neural plans and discrete memory by exact expected sequence payoff."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261230-74'/'src'))
from train74 import (STORE as B74,B73,B72,B71,B70,B69,read,save,same,record,sub,filehash,
                     RUNS,HOLD,LAWS,HISTORY,T,SIZE,CAP,PRICE,REVIEW,
                     predict,resources,features,profile,follow,P,CHECK)
STORE = ROOT/'artifacts'
J,R,STEPS = 4,8,360
CURRICULA = {'moving':[(4,.5),(1,1/6),(2,1/6),(3,1/6)],'fixed':[(4,.75),(0,.25)]}
KEYS = ('a','b','c','d','transition')


def seal(name,data,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    print(name,len(r),filehash(path),flush=True)


def inputs(base):
    b,j,s = np.indices((len(base),J,2)).reshape(3,-1)
    return np.column_stack((base[b],np.eye(J)[j],2*s-1))


def initial(seed):
    rng = np.random.default_rng(seed)
    return dict(a=rng.normal(size=(R,9,20))*.45,b=np.zeros((R,1,20)),
                c=rng.normal(size=(R,20,4))*.35,d=np.zeros((R,1,4)),
                transition=rng.normal(size=(R,J,3,J))*1.2)


def environment(table):
    # Joint probability of current signal and memory event for each plan.
    # G is the joint expected gain over never revising in episode points.
    g = np.zeros((len(table),2,2,4))
    event = np.zeros((2,2,4,3))
    for d,z,s,c,a in np.ndindex(2,2,2,2,4):
        mass = .5*(P[d] if z==s else 1-P[d])*(CHECK if z==c else 1-CHECK)
        test = int(a>=2)
        buy = [0,1,c,1-c][a]
        e = 0 if not test else 1+int(s!=c)
        g[:,d,s,a] += mass*(table[:,z,test,buy]-table[:,z,0,0])
        event[d,s,a,e] += mass
    return g,event


def sequence(mat,curriculum):
    # Augmented row-stochastic operator with the last column accumulating gain.
    levels = [mat]
    for _ in range(4):
        levels.append(levels[-1]@levels[-1])
    grad = np.zeros_like(mat)
    score = np.zeros(len(mat))
    for boundary,weight in curriculum:
        order = [int(i>=boundary) for i in range(4)]
        v = np.zeros((*mat.shape[:2],1,J+1))
        v[...,0] = 1.
        prefix = [v]
        for i in order:
            prefix.append(prefix[-1]@levels[-1][:,:,i])
        score += weight*prefix[-1][...,0,-1].mean(1)/64
        adj = np.zeros_like(v)
        adj[...,-1] = weight/(64*mat.shape[1])
        for t in reversed(range(4)):
            i = order[t]
            grad[:,:,i] += prefix[t].swapaxes(-2,-1)@adj
            adj = adj@levels[-1][:,:,i].swapaxes(-2,-1)
    for x in reversed(levels[:-1]):
        trans = x.swapaxes(-2,-1)
        grad = grad@trans+trans@grad
    return score,grad


def pullback(prob,grad):
    return prob*(grad-(grad*prob).sum(-1,keepdims=True))


def objective(w,x,g,event,curriculum):
    hidden = np.tanh(x@w['a']+w['b'])
    plans = softmax(hidden@w['c']+w['d'],axis=-1).reshape(len(hidden),len(g),J,2,4)
    memory = softmax(w['transition'],axis=-1)
    chance = np.einsum('rbjsa,dsae->rbdje',plans,event)
    mat = np.zeros((*chance.shape[:-2],J+1,J+1))
    mat[...,:J,:J] = np.einsum('rbdje,rjek->rbdjk',chance,memory)
    mat[...,:J,J] = np.einsum('rbjsa,bdsa->rbdj',plans,g)
    mat[...,J,J] = 1.
    score,dm = sequence(mat,curriculum)
    dmem = np.einsum('rbdjk,rbdje->rjek',dm[...,:J,:J],chance)
    dc = np.einsum('rbdjk,rjek->rbdje',dm[...,:J,:J],memory)
    dp = np.einsum('rbdje,dsae->rbjsa',dc,event)
    dp += np.einsum('rbdj,bdsa->rbjsa',dm[...,:J,J],g)
    dz = pullback(plans,dp).reshape(len(hidden),-1,4)
    dh = (dz@w['c'].swapaxes(-2,-1))*(1-hidden**2)
    return score,dict(a=x.T@dh,b=dh.sum(1,keepdims=True),c=hidden.swapaxes(-2,-1)@dz,
                      d=dz.sum(1,keepdims=True),transition=pullback(memory,dmem))


def optimize(seed,x,g,event,curriculum):
    w = initial(seed)
    m,v = [{k:np.zeros_like(z) for k,z in w.items()} for _ in range(2)]
    trace = []
    for step in range(1,STEPS+1):
        score,grad = objective(w,x,g,event,curriculum)
        trace.append(score)
        for k,r in grad.items():
            m[k] = .9*m[k]+.1*r
            v[k] = .999*v[k]+.001*r*r
            w[k] += .035*m[k]/(1-.9**step)/(np.sqrt(v[k]/(1-.999**step))+1.e-8)
    score,_ = objective(w,x,g,event,curriculum)
    return dict(**w,trace=np.vstack([*trace,score]),choice=np.array([score.argmax()]))


def policy(w,base):
    j = w['choice'][0]
    h = np.tanh(inputs(base)@w['a'][j]+w['b'][j])
    plan = softmax(h@w['c'][j]+w['d'][j],axis=1).reshape(len(base),J,2,4)
    return plan,softmax(w['transition'][j],axis=-1)


def train(mode):
    base = {i:profile(resources(i),np.arange(2)) for i in RUNS}
    for k in RUNS:
        path = B74/f'fit_{k}.zip'
        h,w = read(path)
        ids = [i for i in RUNS if i!=k]
        assert h['train']==ids
        x = inputs(np.vstack([base[i] for i in ids]))
        g,event = environment(w['table'].reshape(-1,2,2,2))
        out = {}
        for tag,curriculum in CURRICULA.items():
            record(out,tag,optimize(75000+k,x,g,event,curriculum))
        seal(f'fit_{k}',out,dict(held=k,train=ids,parent=filehash(path)),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    train(mode)
