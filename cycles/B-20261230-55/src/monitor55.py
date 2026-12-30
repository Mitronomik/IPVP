"""Black-box statistical monitoring on three anonymized streams."""
import numpy as np
from itertools import combinations

N = 65536
LIMIT = .04
PAIRS = list(combinations(range(3),2))


def observe(x,roles,order):
    # The apparatus is the only part that sees how the streams are wired.
    channels = np.column_stack((roles.T,np.ones(len(roles[0]))))
    return (x @ (channels/channels.sum(0)))[:,order]


def detect(reference,current):
    return bool(np.any((reference<LIMIT)&(current>=LIMIT)))


def probe(seed,stream,size=32):
    return np.random.default_rng([seed,550,stream]).integers(0,2,(2*N,size))*2.-1


def fit(y,hidden):
    """Three networks. Predict two other channels from each scalar input.

    Aggregate repeated inputs before ridge regression. Targets remain separate.
    Report held-out relative error reduction, symmetrized across directions.
    """
    assert y.shape==(2*N,3)
    mean,sd = y[:N].mean(0),y[:N].std(0)
    assert np.all(sd>0)
    z = (y-mean)/sd
    coefficients,skill,linear = [],[],[]
    for i in range(3):
        others = [j for j in range(3) if j!=i]
        value,ix = np.unique(z[:,i],return_inverse=True)
        tx,vx = ix[:N],ix[N:]
        freq = np.bincount(tx,minlength=len(value))
        sums = np.column_stack([np.bincount(tx,weights=z[:N,j],minlength=len(value))
                                for j in others])
        h = np.column_stack((np.ones(len(value)),np.tanh(value[:,None]*hidden[0]+hidden[1])))
        beta = np.linalg.solve(h.T @ (freq[:,None]*h)+1.e-5*N*np.eye(17),h.T @ sums)
        coefficients.append(beta)
        test = z[N:][:,others]
        def gain(pred):
            return 1-((test-pred[vx])**2).sum(0)/(test**2).sum(0)
        skill.append(gain(h @ beta))
        linear.append(gain(value[:,None]*(value @ sums)/N))
    def scores(gains):
        mat = np.zeros((3,3))
        mat[~np.eye(3,dtype=bool)] = np.ravel(gains)
        return np.sqrt(np.maximum(0,[(mat[i,j]+mat[j,i])/2 for i,j in PAIRS]))
    return dict(score=scores(skill),linear=scores(linear),skill=np.array(skill),
                beta=np.array(coefficients),center=mean,scale=sd)
