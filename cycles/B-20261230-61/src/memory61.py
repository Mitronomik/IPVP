"""Neural action policy, recurrent reader and learned recall choice. No environment rules."""
import numpy as np
from scipy.special import expit,softmax
from run59 import agent as nn

COST = .1
EYE = np.eye(3)


def expand(obs,n):
    batch = np.broadcast_to(obs[:,None,:],(len(obs),n,obs.shape[1]))
    actions = np.broadcast_to(np.eye(n),(len(obs),n,n))
    return np.concatenate([batch,actions],axis=-1)


def estimator(obs,action,result,n,seed):
    examples = np.column_stack((obs,np.eye(n)[action]))
    return nn.fit(examples,result.astype(float),False,seed)


def value(obs,n,model):
    return nn.predict(expand(obs,n),model)


def probabilities(offers,actor):
    flat = offers.reshape(-1,3)
    return softmax(value(flat,3,actor)/.7,axis=-1).reshape(offers.shape)


def sample(probs,u):
    return (u[...,None]>=np.cumsum(probs,axis=-1)[...,:2]).sum(-1).astype('i1')


def observation(query,indicator):
    return np.column_stack((EYE[query],EYE[indicator])).astype('i1')


def encode(slots,commands,query):
    # -1 is an ablation, never a trained symbol.
    cmd = EYE[commands]*(commands>=0)[:,:,None]
    return np.concatenate((EYE[slots],cmd,np.broadcast_to(EYE[query,None,:],cmd.shape)),axis=2)


def forward(x,w,trace=False):
    h = np.zeros((len(x),len(w['bz'])))
    saved = []
    for xt in x.transpose(1,0,2):
        joined = np.concatenate((xt,h),axis=1)
        z = expit(joined@w['z']+w['bz'])
        r = expit(joined@w['r']+w['br'])
        cut = np.concatenate((xt,h*r),axis=1)
        c = np.tanh(cut@w['c']+w['bc'])
        if trace:
            saved.append((joined,cut,z,r,c))
        h = h+z*(c-h)
    return h@w['out']+w['bo'],h,saved


def gradient(x,actions,y,w):
    logits,h,cache = forward(x,w,True)
    loss = np.zeros_like(logits)
    key = np.arange(len(y)),actions
    loss[key] = (expit(logits[key])-y)/len(y)
    grad = {k:np.zeros_like(v) for k,v in w.items()}
    grad['out'] = h.T@loss
    grad['bo'] = loss.sum(0)
    dh = loss@w['out'].T
    width = x.shape[2]
    for joined,cut,z,r,c in reversed(cache):
        prev = joined[:,width:]
        dc = dh*z*(1-c*c)
        dz = dh*(c-prev)*z*(1-z)
        carry = dc@w['c'][width:].T
        dr = carry*prev*r*(1-r)
        for k,source,g in [('c',cut,dc),('z',joined,dz),('r',joined,dr)]:
            grad[k] += source.T@g
            grad['b'+k] += g.sum(0)
        dh = dh*(1-z)+carry*r+dz@w['z'][width:].T+dr@w['r'][width:].T
    return grad,(np.logaddexp(0,logits[key])-logits[key]*y).mean()


def init(rng,dim=24):
    w = {}
    for key in ('z','r','c'):
        w[key] = rng.normal(0,.19,(9+dim,dim))
        w['b'+key] = np.zeros(dim)
    w['out'] = rng.normal(0,.19,(dim,2))
    w['bo'] = np.zeros(2)
    return w


def train(slots,commands,query,actions,hits):
    rng = np.random.default_rng(614)
    x = encode(slots,commands,query)
    w = init(rng)
    first,second = [{k:np.zeros_like(v) for k,v in w.items()} for _ in range(2)]
    t,history = 0,[]
    for epoch in range(40):
        order = rng.permutation(len(x))
        total = 0.
        for start in range(0,len(order),256):
            i = order[start:start+256]
            grad,loss = gradient(x[i],actions[i],hits[i],w)
            t += 1
            total += loss*len(i)
            for k,g in grad.items():
                first[k] = .9*first[k]+.1*g
                second[k] = .999*second[k]+.001*g*g
                w[k] -= .003*first[k]/(1-.9**t)/(np.sqrt(second[k]/(1-.999**t))+1e-8)
        history.append(total/len(x))
    return dict(**w,loss=np.array(history))


def remember(slots,commands,query,reader):
    scores = []
    for i in range(0,len(query),512):
        sl = slice(i,i+512)
        x = encode(slots[sl],commands[sl],query[sl])
        scores.append(expit(forward(x,reader)[0]))
    return np.vstack(scores)


def route(obs,gate):
    p = value(obs,2,gate)
    return p,(p[:,1]-COST>p[:,0])


def act(obs,slots,commands,read,models):
    # Access is decided before any episodic input reaches the reader.
    probs = value(obs,2,models['now'])
    if read.any():
        probs[read] = remember(slots[read],commands[read],obs[read,:3].argmax(1),models['reader'])
    return probs,probs.argmax(1).astype('i1')
