"""Only measured outcomes enter the learner. No hidden axes, modes, effects or acceptance labels."""
import numpy as np
from family34 import Adam
PRICE=.02
SIZES=np.array([512,2048,2048,2048])
I,J=np.triu_indices(6)

def train(seed):
    rng=np.random.default_rng([seed,340])
    n=8192
    p=np.repeat(rng.uniform(.49,.51,(n,1)),4,axis=1)
    p[np.arange(n),rng.integers(1,4,n)]+=(rng.random(n)<.5)*rng.uniform(.025,.075,n)
    observed=rng.binomial(SIZES,p).astype(np.int16)
    later=rng.binomial(2048,p).astype(np.int16)
    perm=rng.permutation(n)
    order=rng.integers(n,size=(600,256))
    logs=dict(observed=observed,later=later,perm=perm)
    x=(observed/SIZES-.5)/.03
    start=dict(w=rng.normal(0,.35,(4,24)),b=rng.normal(0,.12,24),
               v=rng.normal(0,.2,(24,4)),c=np.zeros(4))
    nets=[]
    for label,y in [('true',later),('sham',later[perm])]:
        target=(y/2048-.5)/.03
        net={k:a.copy() for k,a in start.items()}
        opt=Adam()
        history=[]
        for step,ids in enumerate(order):
            h=np.tanh(x[ids]@net['w']+net['b'])
            e=h@net['v']+net['c']-target[ids]
            delta=e/len(ids)
            dh=(delta@net['v'].T)*(1-h*h)
            opt.step(net,dict(w=x[ids].T@dh+.0005*net['w'],b=dh.sum(0),
                              v=h.T@delta+.0005*net['v'],c=delta.sum(0)),.009)
            if step%10==9: history.append(np.mean(e*e))
        logs.update({label+'_'+k:v for k,v in net.items()})
        logs[label+'_curve']=np.array(history)
        nets.append(net)
    return nets,logs

def forecast(net,rates):
    z=(rates-.5)/.03
    return .5+.03*(np.tanh(z@net['w']+net['b'])@net['v']+net['c'])

def choose(value):
    return int(np.argmax(value-np.array([0.,PRICE,PRICE,PRICE])))

def basis(x):
    q=x[:,I]*x[:,J]
    q[:,I==J]=(q[:,I==J]-1.)/np.sqrt(2.)
    return np.column_stack([x,q])

def sums(z,v,y,permuted):
    signed=2.*y-1.
    mixed=2.*permuted-1.
    return np.vstack([v.T@v,z.T@(v*signed[:,None]),z.T@(v*mixed[:,None])])

def extract(stat):
    # Regularised action regression on each standardised feature, then rank-one compression.
    ridge=stat[:7]+np.eye(7)*(.02*np.trace(stat[:7]))
    out=[]
    for block in (stat[7:34],stat[34:]):
        matrix=np.linalg.solve(ridge,block.T).T
        rows=[]
        for m in (matrix[:6],matrix[6:]):
            w,s,vt=np.linalg.svd(m,full_matrices=False)
            rows.append(np.r_[w[:,0],vt[0],s[0]])
        out.append(np.concatenate(rows))
    return np.stack(out)

def alternatives(z,params):
    return np.stack([np.where((z[:,:6]@params[:6])[:,None]>=0,params[6:13],-params[6:13]),
                     np.where((z[:,6:]@params[14:35])[:,None]>=0,params[35:42],-params[35:42])],axis=1)
