"""Secondary, post-run descriptive aggregates, weighted by observed decision counts."""
from pathlib import Path
import numpy as np
import csv
import json
import sys


def describe(periods):
    blocks=[]
    interventions=[]
    for seed in (730291,730303,730319):
        for p in periods:
            with np.load(f'results/events_{seed}_{p}.npz',allow_pickle=False) as d:
                pairs=d['memory']
                phase=d['truth']
                act=d['trace']%8
                i=np.arange(512)[:,None]
                t=d['onset'][:,None]+np.arange(6)
                blocks.append(np.concatenate([act[:,:,i,t],phase[None,:,i,t],
                                               (pairs%8)[None,:,i,t],(pairs//8%8)[None,:,i,t]]))
                selected=np.flatnonzero(d['at']>=0)
                c=d['at'][selected]
                decision=pairs[1,selected,c]
                goal=d['new'][selected]
                actual=act[0,1,selected[:,None],c[:,None]+[1,2]]
                alt=d['shadow'][:,selected,1:]%8
                hit=np.concatenate([actual[None],alt])==goal[:,None]
                g=(decision%8!=goal)&(decision//8%8!=goal)
                interventions.append(np.concatenate([hit.mean(-1),g[None]]))
    arr=np.concatenate(blocks,axis=2)
    a,phase,l,r=arr[:8],arr[8],arr[9],arr[10]
    hits=a==phase
    decisions={}
    possible=((phase!=l)&(phase!=r))[:2]
    outside=((a[0]!=l)&(a[0]!=r))[:2]
    diff=(l!=r)[:2]
    for name,pick in [('all',np.ones_like(diff)),('same',~diff),('different',diff)]:
        decisions[name]=[[int((choice&outside).sum()),int(choice.sum()),outside[choice].mean()]
                         for choice in (pick&possible,pick&~possible)]
    iv=np.hstack(interventions)
    z=iv[:3]
    cond=iv[3].astype(bool)
    def calc(w):
        return [w.shape[1],*w.mean(1).tolist()]
    score={k:h.mean((1,2)).tolist() for k,h in zip(
        ['agent','restricted','random_outside','long','recent','next','cycle','random'],hits)}
    return dict(decisions=decisions,score=score,intervention=calc(z),both=calc(z[:,cond]),
                either=calc(z[:,~cond]),outside=outside.mean((1,2)).tolist(),
                lost_stable=(outside[0]&~possible[0]).mean(),
                shift_delay=np.where(hits[0,1].any(-1),hits[0,1].argmax(-1),6).mean())


if __name__=='__main__':
    text=json.dumps({'3-5':describe([3,4,5]),'7':describe([7])},indent=2,allow_nan=False)+'\n'
    if '--write' in sys.argv:
        with Path('breakdown.json').open('x') as out:
            out.write(text)
    else:
        assert Path('breakdown.json').read_text()==text
    for p,d in json.loads(text).items():
        print('P',p)
        for k,r in d['score'].items():
            print(k,*[round(m*100,3) for m in r])
        print({k:v for k,v in d.items() if k!='score'})
