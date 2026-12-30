"""Independently replay H20 witnesses, the noisy pointer and the sensor action bank.

The routine uses saved sensor responses and frozen weights. It never uses the true
cause or pointer reliability to infer the diagnosis or the delayed witness.
"""
from pathlib import Path
import hashlib
import sys
import numpy as np

MODEL = 'c27c0160ca8fb341bc19f9a93de25154e97cd5a0b0796367a16db57f0e9fc628'
EQ = np.testing.assert_array_equal


def load(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def norm(x):
    return np.sqrt(np.einsum('...i,...i->...',x,x))


def predict(weights,prefix,x):
    def val(k):
        return weights[prefix+'_'+k]
    z = np.tanh(x@val('a')+val('b'))
    return z@val('c')+val('e')


def sensor_input(alarm,width,sigma,response,effect=None):
    n = len(width)
    # H20 no-history heads use two zeros in the memory slots.
    projection = (response*alarm).sum(1)/(.0001+(alarm**2).sum(1))
    x = np.column_stack((8*norm(alarm),5*alarm,10*sigma,width/6,
                         np.zeros((n,2)),np.clip(projection,-4,4),8*norm(response)))
    if effect is not None:
        lengths = norm(effect)
        x = np.column_stack((x,8*lengths.max(1),8*lengths.sum(1)))
    return x


def locate(w,alarm,width,contrib,effect=None):
    z = alarm[:,None,:]
    cosine = (contrib*z).sum(2)/(norm(z)*norm(contrib)+1e-7)
    layers = [5*norm(contrib),cosine,5*norm(contrib-z)]
    if effect is not None:
        layers += [10*norm(effect),10*norm(effect+z)]
    name = 'node_full' if effect is not None else 'node_nomap'
    scores = predict(w,name,np.stack(layers,axis=2))[...,0]
    scores[np.arange(6)[None,:]>=width[:,None]] = -np.inf
    return scores.argmax(1)


def decode(logits,location):
    weights = np.exp(logits-logits.max(axis=-1,keepdims=True))
    p = weights/weights.sum(-1,keepdims=True)
    label = p.argmax(-1)
    action = np.where(label==0,location+1,label+6)
    return label,np.where(p.max(-1)>=.6,action,-1)


def pointers(d,seed,lo,hi):
    """Verify paired random draws by following the seed stream independently."""
    rng = np.random.default_rng(80000+seed)
    n,ticks = d['cause'].shape
    for row in d['cause']:
        k = 0
        cause = rng.integers(3)
        while k<ticks:
            duration = rng.integers(lo,hi+1)
            EQ(row[k:k+duration],cause)
            k += duration
            cause = (cause+rng.integers(1,3))%3
    a = rng.integers(11,16,n)
    b = rng.integers(29,35,n)
    EQ(d['bounds'],np.column_stack((a,b)))
    draw = rng.random((n,ticks))
    rotation = rng.integers(1,3,(n,ticks))
    EQ(rotation,d['rotate'][:,0])
    for i in range(n):
        low = np.zeros((3,ticks),bool)
        low[0,a[i]:b[i]] = True
        low[1,a[i]:] = True
        faithful = draw[i][None,:] < np.where(low,.1,.9)
        faithful[:,0] = False
        EQ(faithful,d['honest'][i])
        EQ(~low,d['high'][i])
    return rotation


def verify(name,w,d,raw,rotation):
    n,ticks = d['witness'].shape
    width = d['width']
    previous = None
    for t in range(ticks):
        cue = np.full((n,3),-1)
        if previous is not None:
            shifted = (previous+rotation[:,t])%3
            cue = np.where(d['honest'][:,:,t],previous[:,None],shifted[:,None])
        EQ(cue,d['cue'][:,:,t])
        context = d['alarm'][:,t],width,d['sigma'][:,t]
        contrib = raw['contrib'][:,t]
        effect = raw['effect'][:,t]
        address = locate(w,context[0],width,contrib)
        measured = locate(w,context[0],width,contrib,effect)
        EQ(address,d['loc'][:,t])
        read = np.where(cue==-1,-1,np.where(cue==0,address[:,None]+1,cue+6))
        EQ(read,d['proposal'][:,:,t,1])
        EQ(d['proposal'][:,:,t,0],-1)
        for q in range(3):
            args = sensor_input(*context,raw['reading'][:,t,q],effect if q==0 else None)
            logits = predict(w,'nohistory'+str(q+1),args)
            guess,candidate = decode(logits,measured if q==0 else address)
            EQ(guess,d['diag'][:,t,q])
            EQ(candidate,d['probe'][:,t,q])
            EQ(np.repeat(candidate[:,None],3,axis=1),d['proposal'][:,:,t,q+2])
        # Only the delayed external response can supply the next record.
        response = sensor_input(*context,raw['delayed'][:,t])
        previous = predict(w,'nohistory2',response).argmax(-1)
        EQ(previous,d['witness'][:,t])
    print(name,n*ticks,'witnesses,',3*n*(ticks-1),'pointer deliveries and',
          3*n*ticks,'sensor decisions including address and abstention matched')


def run(root,source):
    model = source if source.is_file() else source.resolve().parents[1]/'imports/life-h20/20261230/results/models.npz'
    if hashlib.sha256(model.read_bytes()).hexdigest()!=MODEL:
        raise ValueError('H20 weights differ from pinned archive')
    w = load(model)
    for name,seed,lo,hi in [('test',211101,4,11),('confirm',211201,2,7)]:
        d = load(root/(name+'.npz'))
        raw = load(root/(name+'-physical.npz'))
        rotation = pointers(d,seed,lo,hi)
        verify(name,w,d,raw,rotation)


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B replay_memory21.py LIFE_RESULTS CHOICE_DIR_OR_MODELS_NPZ')
    run(Path(sys.argv[1]),Path(sys.argv[2]))
