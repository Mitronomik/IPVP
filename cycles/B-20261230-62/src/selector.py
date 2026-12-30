"""Neural reader. There is no environment transition or address comparison here."""
import numpy as np
from scipy.special import expit


def tokens(s,c,q,m):
    return (((m[:,None]*3+q[:,None])*3+s)*3+c).astype('i1')


def features(s,q,m):
    n,t = s.shape
    last = s[:, -(t//4):]
    freq = np.stack([(last==i).mean(1) for i in range(3)],axis=1)
    addr = np.eye(3)[q]
    return np.column_stack((np.full(n,t/64),m,addr,(addr[:,:,None]*freq[:,None]).reshape(n,9)))


def init(rng):
    def normal(*shape):
        return rng.normal(size=shape)*.2
    return dict(g=normal(54),a=normal(3,4,4),b=normal(3,4),
                start=normal(4),o=normal(4,2),bias=np.zeros(2))


def gradient(w,tokens,c,choice,hit):
    n = len(c)
    h = np.broadcast_to(w['start'],(n,4))
    hist = []
    gate = expit(w['g'])
    for k,j in zip(tokens.T,c.T):
        z = gate[k,None]
        r = np.tanh(np.einsum('bi,bij->bj',h,w['a'][j])+w['b'][j])
        hist.append((h,r,z,k,j))
        h = h+z*(r-h)
    logits = h@w['o']+w['bias']
    idx = np.arange(n),choice
    y = logits[idx]
    dl = np.zeros_like(logits)
    dl[idx] = (expit(y)-hit)/n
    d = {k:np.zeros_like(v) for k,v in w.items()}
    d['o'] = h.T@dl
    d['bias'] = dl.sum(0)
    dh = dl@w['o'].T
    for old,r,z,k,j in reversed(hist):
        dz = (dh*(r-old)).sum(1)*z[:,0]*(1-z[:,0])
        d['g'] += np.bincount(k,weights=dz,minlength=54)
        dy = dh*z*(1-r*r)
        for op in range(3):
            use = j==op
            d['a'][op] += old[use].T@dy[use]
            d['b'][op] += dy[use].sum(0)
        dh = (1-z)*dh+np.einsum('bj,bij->bi',dy,w['a'][j])
    d['start'] = dh.sum(0)
    return d,(np.logaddexp(0,y)-hit*y).mean()


def train(data,seed):
    rng = np.random.default_rng(seed)
    w = init(rng)
    a,b = [{k:np.zeros_like(v) for k,v in w.items()} for _ in range(2)]
    ids = tokens(*data[:4])
    t,loss = 0,[]
    for _ in range(30):
        order = rng.permutation(len(ids))
        total = 0.
        for start in range(0,len(ids),256):
            i = order[start:start+256]
            grad,value = gradient(w,ids[i],data[1][i],data[4][i],data[5][i])
            t += 1
            total += value*len(i)
            for name,g in grad.items():
                a[name] = .9*a[name]+.1*g
                b[name] = .999*b[name]+.001*g*g
                w[name] -= .02*a[name]/(1-.9**t)/(np.sqrt(b[name]/(1-.999**t))+1e-8)
        loss.append(total/len(ids))
    return dict(**w,loss=np.array(loss))


def mask(w,s,c,q,m):
    return w['g'][tokens(s,c,q,m)]>=0


def act(w,c,keep):
    h = np.tile(w['start'],(len(c),1))
    for j,k in zip(c.T,keep.T):
        if k.any():
            u = j[k]
            h[k] = np.tanh(np.einsum('bi,bij->bj',h[k],w['a'][u])+w['b'][u])
    return (h@w['o']+w['bias']).argmax(1).astype('i1')
