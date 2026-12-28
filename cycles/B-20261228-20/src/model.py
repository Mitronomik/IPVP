"""Neural models for 20. No labels of ambiguity, actions, causal roles or number of modes."""
import sys
import numpy as np
from scipy.special import expit, softmax
from cohort import P, OLD
sys.path.append(str(P/'src'))
sys.path.append(str(OLD/'src'))
from experiment import gate

BITS = ((np.arange(16)[:,None]>>np.arange(4)) & 1).astype('i1')
H = 32
PRICE = .20


def encode(bits):
    return bits @ np.array([1,2,4,8])


def snapshots(parent, tape):
    s = np.zeros((len(tape),4))
    n = s.copy()
    f = s+.5
    output = []
    for t,b in enumerate(tape.swapaxes(0,1)):
        g = gate(parent[None],s,n,f,b.astype(float))
        s,n,f = g*s+b,g*n+1,.65*f+.35*b
        if t in (47,71):
            output.append(2*(s+.5)/(n+1)-1)
    return np.stack(output,1)


def sequence(snap, distract):
    seq = np.zeros((2+distract.shape[1],len(snap),5))
    seq[:2,:,:4] = snap.swapaxes(0,1)
    seq[:2,:,4] = 1.
    seq[2:,:,:4] = 2.*distract.swapaxes(0,1)-1
    return seq


class Adam:
    def __init__(self):
        self.m,self.v,self.t = {},{},0

    def step(self, p, grad, lr):
        self.t += 1
        for k,d in grad.items():
            self.m[k] = .9*self.m.get(k,0)+.1*d
            self.v[k] = .999*self.v.get(k,0)+.001*d*d
            p[k] -= lr*(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1.e-8)


def init_memory(rng):
    def w(a,b):
        return rng.normal(size=(a,b))*np.sqrt(2/(a+b))
    return dict(g=w(H+5,2*H),bg=np.zeros(2*H),c=w(H+5,H),bc=np.zeros(H),
                out=w(H,16),bias=np.zeros(16))


def memory(p, seq, cache=None):
    state = np.zeros((seq.shape[1],H))
    for ob in seq:
        v = np.concatenate([ob,state],1)
        zr = expit(v@p['g']+p['bg'])
        z,r = zr[:,:H],zr[:,H:]
        u = np.concatenate([ob,r*state],1)
        new = np.tanh(u@p['c']+p['bc'])
        if cache is not None:
            cache.append((v,z,r,u,new,state))
        state = state + z*(new-state)
    return state@p['out']+p['bias'],state


def mem_grad(p, seq, target):
    cache = []
    logits,last = memory(p,seq,cache)
    prob = softmax(logits,axis=1)
    ix = np.arange(len(target)),target
    loss = -np.log(prob[ix]).mean()
    prob[ix] -= 1
    dy = prob/len(target)
    grad = {k:np.zeros_like(x) for k,x in p.items()}
    grad['out'],grad['bias'] = last.T@dy,dy.sum(0)
    dh = dy@p['out'].T
    for v,z,r,u,new,state in reversed(cache):
        dc = dh*z*(1-new*new)
        grad['c'] += u.T@dc
        grad['bc'] += dc.sum(0)
        drh = dc@p['c'][5:].T
        dg = np.concatenate([dh*(new-state)*z*(1-z),drh*state*r*(1-r)],1)
        grad['g'] += v.T@dg
        grad['bg'] += dg.sum(0)
        dh = dh*(1-z)+drh*r+dg@p['g'][5:].T
    return loss,grad


def fit_memory(rng, seq, y):
    p = init_memory(rng)
    opt = Adam()
    losses = []
    for i in range(1600):
        idx = rng.integers(len(y),size=96)
        batch = seq[:,idx].copy()
        batch[2:,:,:4] = rng.choice([-1.,1.],size=batch[2:,:,:4].shape)
        loss,grad = mem_grad(p,batch,y[idx])
        opt.step(p,grad,.007 if i<1300 else .002)
        losses.append(loss)
    return p,np.array(losses)


def small(rng,inputs):
    return dict(w=rng.normal(0,.65,(inputs,24)),b=rng.normal(0,.25,24),
                v=rng.normal(0,.15,24),a=np.zeros(1))


def evaluate(p,x):
    return np.tanh(x@p['w']+p['b'])@p['v']+p['a'][0]


def grad_head(p,x,d):
    h = np.tanh(x@p['w']+p['b'])
    back = d[:,None]*p['v']*(1-h*h)
    return dict(w=x.T@back,b=back.sum(0),v=h.T@d,a=np.array([d.sum()]))


def respond(p, logits, calib, obj, answer):
    # The same additive likelihood correction is applied to all compatible states.
    trust = evaluate(p,calib)
    return logits+trust[:,None]*(BITS.T[obj]==answer[:,None])


def action(q,logits,calib):
    marginal = softmax(logits,axis=1)@BITS
    feat = np.empty((len(calib),4,4,3))
    feat[:,:,:,0] = 2*marginal[:,:,None]-1
    feat[:,:,:,1:] = calib[:,None,:,:]
    value = evaluate(q,feat)
    flat = value.reshape(len(calib),16)
    return np.where(flat.max(1)>PRICE,flat.argmax(1),16),value
