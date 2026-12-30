"""Recompute three fitted bias corrections and the post-trial choices from frozen weights."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np


def outputs(graph,w):
    # Use only active nodes, without the padding used in the training code.
    x=graph['x']
    node,edge=graph['node'],graph['edge']
    obs,history=graph['world'],graph['history']
    result=np.zeros((*x.shape[:-1],2))
    for key in np.ndindex(x.shape[:-1]):
        width=int(round(12*x[key][0]))
        assert width in (3,6,9)
        np.testing.assert_array_equal(node[key][:,12],np.arange(len(node[key]))<width)
        h=np.tanh(node[key][:width,:12]@w['a'] + w['b'])
        b=edge[key][:width,:width]
        embed=np.tanh(h@w['self']+b@(h@w['into'])+b.T@(h@w['out'])+w['bias']).mean(0)
        features=np.concatenate((x[key],obs[key],history[key],embed))
        z=np.tanh(features@w['p']+w['q'])
        result[key]=(z@w['r']+w['s'])/100
    return result


def verify_terminal(signal,context,actual,w):
    selected=actual>=0
    q=signal[selected]
    pair=np.column_stack([context[selected],q*10,100*(q[:,1:3]-q[:,3:5])])
    scores=np.tanh(pair@w['a']+w['b'])@w['c']+w['d']
    np.testing.assert_array_equal(scores.argmax(1),actual[selected])
    return int(selected.sum())


def read(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def check(root):
    networks=read(root/'models.npz')
    def part(prefix):
        return {k[len(prefix):]:v for k,v in networks.items() if k.startswith(prefix)}
    ensemble=[part(f'full_{i}_') for i in range(3)]
    post=part('terminal_')
    print('models.npz',sha256((root/'models.npz').read_bytes()).hexdigest())
    for name in ('cal','test','confirm'):
        graph=read(root/(name+'-graph.npz'))
        data=read(root/(name+'.npz'))
        choice=data['panel_act']
        width=np.rint(graph['x'][...,0]*12).astype(int)
        np.testing.assert_array_equal(width<9,choice>=0)
        if name=='cal':
            signal=data['trial']
            panel=data['panel']
            J=((4*panel[...,0]+panel[...,1])/5+panel[...,2]/2e9).mean(-1)
            i,j=np.indices(width.shape)
            truth=np.stack([J[:,:,0,0]-J[:,:,0,1],
                            J[:,:,0,0]-J[i,j,1,np.maximum(0,choice)]],axis=-1)
        else:
            signal=read(root/(name+'-signals.npz'))['panel_trial']
            saved=data['predictions'][:,:,data['variants'].tolist().index('full')]
        total=verify_terminal(signal,graph['x'],choice,post)
        for k,w in enumerate(ensemble):
            raw=outputs(graph,w)
            for n in (3,6):
                use=width==n
                if name=='cal':
                    offset=(raw[use]-truth[use]).mean(0)
                    np.testing.assert_allclose(offset,w['offset'][n//3],atol=1.e-12,rtol=0.)
                else:
                    estimated=raw[use]-w['offset'][n//3]
                    np.testing.assert_allclose(estimated,saved[use][:,k],atol=1.e-12,rtol=0.)
        print(name,total,'post-trial actions, three ensemble members, two widths, both effects OK')


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B calibration19.py LIFE_RESULTS')
    check(Path(sys.argv[1]))
