"""Two learned regressors. Training rewards are always held out from features."""
from world import *
def score(z,x):
    w=[z[f'w{i}'] for i in range(6)]
    a=np.tanh((x-z['m'])/z['sd']@w[0]+w[1])
    v=np.tanh(a@w[2]+w[3])
    return ((v@w[4]+w[5])[...,0]*z['scale']+z['mean'])
