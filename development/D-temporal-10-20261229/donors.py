"""Exploratory one-step substitution. Histories follow net up to each current choice."""
import json
from pathlib import Path
import sys
import numpy as np


def playback(d,w,m):
    paid = d['buy']
    # Clock-major arrangement, with 8 paid rows per group.
    t,i = np.where(paid.T)
    t,i = (v.reshape(192,32) for v in (t,i))
    truth = d['phase'][i,t]
    low = d['confidence'][i,t]<.75
    active = np.broadcast_to(d['start'][:,None],paid.shape).copy()
    for j in ([],[1],[0,1,2])[m]:
        active ^= np.arange(192)>=d['times'][:,j,None]
    role = active[i,t]
    a,b = d['A'][w,i,t],d['B'][w,i,t]
    def tip(choice):
        return np.where(choice==role,a,b)
    def hit(choice):
        return np.where(low,tip(choice),d['L'][i,t])==truth
    chosen = d['action'][w,m,0,i,t]
    realized = hit(chosen).astype(float)
    replayed = hit(d['action'][w,m,4,i,t])
    widths = d['width'][w,m,i,t]
    index = np.searchsorted([4,12,32],widths)
    # Restore each recommendation from the actual history of net.
    correct = tip(chosen)==truth
    observed = np.where(correct,1,-3)*np.where(low==(chosen==0),1,-1)
    history = np.zeros((64,32),int)
    scores = np.empty((192,32,3),float)
    options = np.empty_like(scores,dtype=np.int8)
    for step,rows in enumerate(i):
        sums = np.column_stack([history[rows,-k:].sum(1) for k in (4,12,32)])
        options[step] = np.where(sums==0,d['coin'][rows,step,None],sums<0)
        history[rows,:-1] = history[rows,1:]
        history[rows,-1] = observed[step]
    for j in range(3):
        scores[...,j] = hit(options[...,j])
    def select(array,ids):
        return np.take_along_axis(array,ids[...,None],axis=-1)[...,0]
    np.testing.assert_array_equal(select(options,index),chosen)
    np.testing.assert_array_equal(select(scores,index),realized)
    # Shift exactly as in the main comparison, but keep the recipient's net history.
    donated = np.roll(index,8,axis=1)
    direct = select(scores,donated)
    # Average all 24 donors from the other three groups at the same clock step.
    onehot = np.eye(3)[index]
    all_counts = onehot.sum(1,keepdims=True)
    own = onehot.reshape(192,4,8,3).sum(2).repeat(8,axis=1)
    counts = all_counts-own
    assert (counts.sum(2)==24).all()
    np.testing.assert_array_equal(counts.sum(1),24*all_counts[:,0])
    score24 = (scores*counts).sum(2)/24
    advantage = dict(total=realized-replayed,immediate=realized-direct,
                     history=direct-replayed,immediate24=realized-score24)
    assert np.array_equal(advantage['immediate']+advantage['history'],advantage['total'])
    # No differences in external payment. Every unpaid step contributes zero.
    return {k:x.sum()/paid.size for k,x in advantage.items()}


def estimate(values):
    mean = np.mean(values)
    delta = 2.178813*np.std(values,ddof=1)/np.sqrt(13)
    return dict(mean=mean,low=mean-delta,high=mean+delta)


def main(root):
    data = {}
    periods = {}
    report = json.loads((root/'summary.json').read_text())
    for seed in range(901001,901014):
        with np.load(root/f'events_{seed}.npz',allow_pickle=False) as archive:
            d = dict(archive)
        for w,world in enumerate(('strong','weak','null')):
            for label,offset in [('before',-12),('early',0),('late',16)]:
                t = d['times'][:,:,None]+offset+np.arange(12)
                i = np.arange(64)[:,None,None]
                delta = d['width'][w,0,i,t]-d['width'][w,2,i,t]
                val = delta[d['buy'][i,t]].mean()
                periods.setdefault(world,{}).setdefault(label,[]).append(val)
            for m,mode in enumerate(('stable','single','triple')):
                data.setdefault(world,{}).setdefault(mode,[]).append(playback(d,w,m))
    for world,by_mode in data.items():
        for mode,group in by_mode.items():
            summary = {k:estimate([row[k] for row in group]) for k in group[0]}
            expected = report['cells'][world][mode]['estimates']['vs_shift']
            for k,v in summary['total'].items():
                assert abs(v-expected[k])<1e-12
            by_mode[mode] = summary
    for w,period in periods.items():
        periods[w] = {k:estimate(v) for k,v in period.items()}
        for k,v in periods[w]['early'].items():
            assert abs(v-report['shortening'][w][k])<1e-12
    print(json.dumps(dict(donors=data,stable_minus_triple_width=periods),indent=2,allow_nan=False))


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise ValueError('python3 donors.py RESULTS')
    main(Path(sys.argv[1]))
