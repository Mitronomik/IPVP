"""Independently replay the node selectors, threshold control and contributions in H20."""
import argparse
from pathlib import Path
import numpy as np


def locations(healthy,alarm,effect,w,kind):
    size = np.sqrt((healthy**2).sum(1))
    axes = [5*size,(healthy @ alarm)/(size*np.linalg.norm(alarm)+1.e-7),
            5*np.linalg.norm(healthy-alarm,axis=1)]
    if kind!='nomap':
        z = np.roll(effect,1,axis=0) if kind=='shuffle' else effect
        axes.extend([10*np.linalg.norm(z,axis=1),10*np.linalg.norm(z+alarm,axis=1)])
    key = 'node_'+('nomap' if kind=='nomap' else 'full')+'_'
    h = np.tanh(np.column_stack(axes) @ w[key+'a']+w[key+'b'])
    return int(np.argmax((h @ w[key+'c']).ravel()+w[key+'e'][0]))


def features(packed,n,initial):
    W = packed[:4*n].reshape(n,4)
    start = n*(4+n)
    C = packed[start:start+2*n].reshape(2,n)
    bias = packed[start+2*n:start+3*n]
    x = initial[:,[0,1,4,5]]
    return np.tanh(x @ W.T+bias)[:,:,None]*C.T


def run(root):
    if not __debug__:
        raise RuntimeError('Assertions required')
    with np.load(root/'models.npz',allow_pickle=False) as z:
        w = {k:z[k] for k in z.files if k.startswith('node_')}
    for name in ('test','confirm'):
        with np.load(root/(name+'.npz'),allow_pickle=False) as z:
            width,alarm,target,eff,contrib,dnode,rule,read = [z[k] for k in
                ('width','alarm','target','effect','contrib','dnode','rule','reading')]
        with np.load(root/(name+'-raw.npz'),allow_pickle=False) as z:
            initial,starts,gains = z['initial'],z['start'],z['loss_gain']
        match = np.zeros_like(dnode)
        verify = np.zeros_like(rule)
        for i,n in enumerate(width):
            vec = features(starts[i],int(n),initial[i])
            np.testing.assert_allclose(vec,contrib[i,:,:n],rtol=0.,atol=1.e-13)
            for t in range(4):
                a = alarm[i,t]
                c = vec[t]
                np.testing.assert_allclose(a,gains[i,t]*c[target[i,t]],rtol=0.,atol=1.e-13)
                top = 1+np.linalg.norm(c,axis=1).argmax()
                for r in range(3):
                    y = read[i,r,t,1]
                    ratio = (a @ y)/max(1.e-24,float(a @ a))
                    verify[i,r,t] = 7 if ratio<-.5 else 8 if ratio>.5 else top
                    for j,kind in enumerate(('full','nomap','shuffle')):
                        match[i,r,t,j] = locations(c,a,eff[i,r,t,:n],w,kind)
        np.testing.assert_array_equal(match,dnode)
        np.testing.assert_array_equal(verify,rule)
        print(name,'512 healthy contribution matrices, 4608 node choices and 1536 threshold actions matched')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('life_results',type=Path)
    run(p.parse_args().life_results)
