"""No access to the true network, fault location, cause or unchosen rewards."""
import numpy as np
from scipy.special import expit
from run57 import g,ag

COST = .2
D = g.DOMAIN
X = np.concatenate([ag.grid(m) for m in D])
FIRST = np.r_[0,np.cumsum(D)[:-1]]
ROWS = np.arange(len(D))
INDEX = FIRST[:,None]+np.arange(64)
PAD = np.arange(64)[None,:]>=D[:,None]


def predict(profile,h,keep=None,linear=False):
    if linear:
        y = ag.interpolate(profile,X)
    else:
        if keep is None:
            beta,_ = ag.student(profile,h)
        else:
            sub = profile[keep]
            a = ag.basis(ag.X[keep],h)
            b = sub/np.maximum(1e-12,np.sqrt((sub**2).mean(0)))
            beta = np.linalg.solve(a.T@a+.001*len(a)*np.eye(a.shape[1]),a.T@b)
        y = ag.basis(X,h)@beta
    slots = y[INDEX]
    slots[PAD] = -np.inf
    weak = slots.max(1).argmin(1)
    miss = slots[ROWS,:,weak]
    common = slots.min(2)
    choose = -miss.max(1)>=common.max(1)
    return np.column_stack((np.where(choose,miss.argmax(1),common.argmax(1)),
                            np.where(choose,-miss.max(1),common.max(1))))


def plan(old,radius,seen,n,l):
    reachable = np.abs(D[:,None]-old).min(1)<=radius
    assert (reachable[seen]).all()
    areas = (~reachable,reachable&~seen,seen)
    features,requests,risks = [],[],[]
    for k,area in enumerate(areas):
        if not area.any():
            features.extend([0.]*7)
            requests.append((-1,-1))
            risks.append(-1.)
            continue
        a,b = [np.argmax(np.where(area,t[:,1],-np.inf)) for t in (n,l)]
        focus = np.array([n[a,1],l[b,1],n[b,1],l[a,1]])
        features.extend([1.,float(n[a,1]>0),float(l[b,1]>0),*np.tanh(80*focus)])
        idx,table = (b,l) if k==2 else (a,n)
        requests.append((D[idx],int(table[idx,0])))
        risks.append(table[idx,1])
    return np.array(features),np.array(requests),np.array(risks)


def actuator(old,target,radius):
    # A tanh window isolates a single integer input. Its displacement
    # rounds to the chosen delta while every other displacement rounds to zero.
    i = np.argmin(abs(old-target))
    m = old[i]
    delta = target-m
    assert abs(delta)<=radius
    p = np.zeros(25)
    p[:2] = 280
    p[8:10] = -10*(m-36+np.array([-.5,.5]))
    s = np.arctanh(delta/(radius+.01))/2
    p[16:18] = s,-s
    return p


def generate(p,old,radius):
    a = np.tanh((old[:,None]-36)/28*p[:8]+p[8:16])
    return (old+np.rint(radius*np.tanh(a@p[16:24]+p[24])).astype(int)).clip(8,64)


def fit(x,actions,feedback,shuffle=False):
    rng = np.random.default_rng(582)
    if shuffle:
        feedback = np.random.default_rng([582,1]).permutation(feedback)
    weights = [rng.normal(size=(x.shape[1],32))*.18,np.zeros(32),
               rng.normal(size=(32,3))*.16,np.zeros(3)]
    m,v = [[np.zeros_like(w) for w in weights] for _ in range(2)]
    loss,t = [],0
    for _ in range(60):
        order = rng.permutation(len(x))
        total = 0.
        for start in range(0,len(order),128):
            i = order[start:start+128]
            a,b,c,d = weights
            h = np.tanh(x[i]@a+b)
            z = h@c+d
            key = np.arange(len(i)),actions[i]
            target = feedback[i]
            total += (np.logaddexp(0,z[key])-target*z[key]).sum()
            dz = np.zeros_like(z)
            dz[key] = (expit(z[key])-target)/len(i)
            dh = (dz@c.T)*(1-h*h)
            t += 1
            for j,grad in enumerate([x[i].T@dh,dh.sum(0),h.T@dz,dz.sum(0)]):
                m[j] = .9*m[j]+.1*grad
                v[j] = .999*v[j]+.001*grad**2
                weights[j] -= .003*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        loss.append(total/len(x))
    return dict(zip(('w','b','u','c','loss'),weights+[np.array(loss)]))


def decide(x,requests,net):
    p = expit(np.tanh(x@net['w']+net['b'])@net['u']+net['c'])
    score = np.where(requests[:,:,0]>=0,p,-1)
    return p,np.where(score.max(1)>COST,score.argmax(1),3)
