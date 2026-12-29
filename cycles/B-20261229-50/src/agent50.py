"""Competing input transformations. Only x, observed binary outcomes and payoffs."""
import numpy as np
from scipy.special import expit
from agent49 import Adam,forward,forecast,apply

STEPS,BATCH,PENALTY = 1800,256,.00015


def initialize(rng):
    return dict(u=rng.normal(size=(1,16)),b=rng.normal(0,.6,16),
                v=np.zeros((16,2)),d=np.zeros(2))


def encode(model,x,j,cache=False):
    if model is None:
        return x
    z = x[:,[1-j]]
    h = np.tanh(z @ model['u']+model['b'])
    coeff = h @ model['v']+model['d']
    out = x.copy()
    out[:,j] += coeff[:,0]*x[:,j]+coeff[:,1]
    return (out,z,h) if cache else out


def gradient(model,rate,x,y,j):
    out,z,h = encode(model,x,j,True)
    logits,(_,a,b) = forward(rate,out)
    logits = logits.ravel()
    changes = out[:,j]-x[:,j]
    loss = np.mean(np.logaddexp(0.,logits)-y*logits+PENALTY*changes**2)
    # Backpropagate through the original predictor without updating it.
    db = (expit(logits)-y)[:,None]*rate['w'].T*(1-b*b)
    da = (db @ rate['v'].T)*(1-a*a)
    dx = (da @ rate['u'][j]+2*PENALTY*changes)/len(x)
    dc = np.column_stack((dx*x[:,j],dx))
    dh = (dc @ model['v'].T)*(1-h*h)
    return loss,dict(u=z.T @ dh,b=dh.sum(0),v=h.T @ dc,d=dc.sum(0))


def fit(seed,rate,x,y,j,lr):
    rng = np.random.default_rng([seed,502])
    model,opt = initialize(rng),Adam()
    curve = []
    for i in range(STEPS):
        ix = rng.integers(len(y),size=BATCH)
        loss,grad = gradient(model,rate,x[ix],y[ix],j)
        opt.step(model,grad,lr*(1-.98*i/STEPS))
        if i%10==0 or i==STEPS-1:
            curve.append([i,loss])
    return model,np.array(curve)


def paired(old,new,y,g):
    err = (old-y)**2-(new-y)**2
    cash = (apply(new,g).astype(float)-apply(old,g))*g[y]
    return np.array([err.mean(),err.std(ddof=1)/np.sqrt(len(y)),
                     cash.mean(),cash.std(ddof=1)/np.sqrt(len(y))])


def select(stats):
    ok = (stats[:,0]>3*stats[:,1]) & (stats[:,2]>3*stats[:,3])
    return int(np.argmax(np.where(ok,stats[:,0],-np.inf))) if ok.any() else -1


def learn(seed,rate,g,train,validation,lr=.007):
    x,y = validation
    old = forecast(rate,x)
    result = {}
    stats = []
    for j in (0,1):
        model,curve = fit(seed,rate,*train,j,lr)
        new = forecast(rate,encode(model,x,j))
        stats.append(paired(old,new,y,g))
        result.update({str(j)+'_'+k:v for k,v in dict(**model,curve=curve).items()})
    result['stats'] = np.array(stats)
    result['choice'] = np.array([select(result['stats'])])
    return result
