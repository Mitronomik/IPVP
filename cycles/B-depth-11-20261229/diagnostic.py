"""Exploratory breakdown after the registered tests. No fitting or change of gate."""
import json
from pathlib import Path
import sys
import numpy as np

def ci(z):
    v = np.asarray(z)
    assert v.shape==(13,)
    d = 2.178813*v.std(ddof=1)/np.sqrt(13)
    return [v.mean(),v.mean()-d,v.mean()+d]


def summarize(root):
    data = {}
    for seed in range(51001,51014):
        with np.load(root/f'line{seed}.npz',allow_pickle=False) as line:
            for k in ('probe','future','score','bias','global_bias'):
                data.setdefault(k,[]).append(line[k])
    probe,future,score,bias,global_bias = [np.stack(data[k]) for k in
                                            ('probe','future','score','bias','global_bias')]
    net = score>0
    gain = (probe[...,None]+future)/[256,4224]
    diff = bias-global_bias[:,None,None]
    out = {}
    for i,w in enumerate(('base','held','mix')):
        out[w] = {}
        for j,h in enumerate(('short','long')):
            active = net[:,i,:,j]
            g = gain[:,i,:,j]
            value = active*g
            positive = g>0
            increased = diff[:,i]>0
            equal = diff[:,i]==0
            best_uniform = g.mean(1).clip(min=0)
            within = np.mean(value,1)-np.mean(active,1)*np.mean(g,1)
            out[w][h] = dict(
                updates=int(active.sum()),opportunities=int(positive.sum()),
                realized=int((active&positive).sum()),losses=int((active&(g<0)).sum()),
                raised=int((active&increased).sum()),same=int((active&equal).sum()),
                lowered=int((active&~increased&~equal).sum()),
                added_if_higher=ci((value*increased).mean(1)),
                added_if_lower=ci((value*~increased*~equal).mean(1)),
                added_if_same=ci((value*equal).mean(1)),
                positive_component=ci(value.clip(min=0).mean(1)),
                negative_component=ci(value.clip(max=0).mean(1)),
                within=ci(within),decide_after_seeing_average=ci(best_uniform),
                predicted_net=ci((active*score[:,i,:,j]).mean(1)),
                realized_net=ci(value.mean(1)),
                forecast_gap=ci((active*score[:,i,:,j]-value).mean(1)))
    gp = gain[:,:2]
    choices = net[:,:2]
    match_cell = choices.mean(axis=2)*gp.mean(axis=2)
    match_horizon = choices.mean(axis=(1,2))*gp.mean(axis=(1,2))
    outcome = (gp*choices).mean((1,2,3))
    out['decomposition'] = dict(within=ci(outcome-match_cell.mean((1,2))),
       environment=ci(match_cell.mean((1,2))-match_horizon.mean(1)),
       total=ci(outcome-match_horizon.mean(1)),best_by_cell=ci(gp.mean(2).clip(min=0).mean((1,2))),
       oracle=ci(gp.clip(min=0).mean((1,2,3))))
    return out


if __name__=='__main__':
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2,allow_nan=False))
