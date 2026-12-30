"""Neural composition of two ordered distributions. No environment semantics."""
import numpy as np
from scipy.special import expit,softmax


def init(k,rng):
    return {key:rng.normal(0,.35,shape) for key,shape in
            [('input',(4,k)),('join',(k,k,k)),('head',(k,2,2))]}


def softgrad(w,x,start,a,y):
    # The binary tree shares weights across positions and depths.
    emb = softmax(w['input'],axis=-1)
    kernel = softmax(w['join'],axis=-1)
    head = expit(w['head'])
    k = len(kernel)
    n = len(x)
    h = emb[x].reshape(-1,k)
    cache = []
    mat = kernel.reshape(k*k,k)
    while len(h)>n:
        l,r = h[::2],h[1::2]
        outer = (l[:,:,None]*r[:,None,:]).reshape(-1,k*k)
        cache.append((l,r,outer))
        h = outer@mat
    values = head[:,start,a].T
    p = (h*values).sum(1).clip(1e-12,1-1e-12)
    loss = -np.where(y,np.log(p),np.log1p(-p)).mean()
    dp = ((p-y)/(p*(1-p)*n))[:,None]
    dv = np.zeros_like(head)
    for i in range(2):
        for j in range(2):
            use = (start==i)&(a==j)
            dv[:,i,j] = (h[use]*dp[use]).sum(0)
    dh = dp*values
    dm = np.zeros_like(mat)
    for l,r,outer in reversed(cache):
        dm += outer.T@dh
        pair = (dh@mat.T).reshape(-1,k,k)
        back = np.empty((len(l)*2,k))
        back[::2] = np.einsum('bij,bj->bi',pair,r)
        back[1::2] = np.einsum('bij,bi->bj',pair,l)
        dh = back
    de = np.zeros_like(emb)
    np.add.at(de,x.ravel(),dh)
    def deriv(h,g):
        return h*(g-(h*g).sum(-1,keepdims=True))
    return dict(input=deriv(emb,de),join=deriv(kernel,dm.reshape(kernel.shape)),
                head=dv*head*(1-head)),loss


def fit(rows,k,seed):
    rng = np.random.default_rng(seed)
    w = init(k,rng)
    u,v = [{key:np.zeros_like(value) for key,value in w.items()} for _ in range(2)]
    t,history = 0,[]
    for stage in range(len(rows)):
        for _ in range(8):
            batches = [(j,ix) for j,d in enumerate(rows[:stage+1])
                       for ix in rng.permutation(len(d[0])).reshape(-1,256)]
            rng.shuffle(batches)
            epoch = 0.
            for j,ix in batches:
                grad,loss = softgrad(w,*(a[ix] for a in rows[j]))
                epoch += loss
                t += 1
                for name,g in grad.items():
                    u[name] = .9*u[name]+.1*g
                    v[name] = .999*v[name]+.001*g*g
                    w[name] -= .05*u[name]/(1-.9**t)/(np.sqrt(v[name]/(1-.999**t))+1e-8)
            history.append(epoch/len(batches))
    return dict(**w,loss=np.array(history))


def hard(w):
    return tuple(w[k].argmax(-1).astype('u1') for k in ('input','join','head'))


def tree(h,x):
    emb,j,_ = h
    z = emb[x]
    while z.shape[1]>1:
        assert z.shape[1]%2==0
        z = j[z[:,::2],z[:,1::2]]
    return z[:,0]
