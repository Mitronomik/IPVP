"""Descriptive decomposition after the primary fork. No new fitting or reference changes."""
import json
from pathlib import Path
import sys
import numpy as np


def read(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def count(mask):
    return int(mask.sum())


def describe(root,out):
    d = read(root/'test.npz')
    q = read(out/'orders.npz')
    scores = read(out/'scores.npz')
    one = (q['one']>0).astype(int)
    two = (scores['two']>0).astype(int)
    choose = q['buy']
    period = scores['y']
    repeat = scores['gains']
    gains = scores['extra']
    def pick(values,act):
        return np.take_along_axis(values,act[...,None],axis=-1)[...,0]
    def decision(ai,bi,buy,gain,effect,y,forecast):
        result = {}
        for tag,mask in [('ordered',buy),('refused',~buy),('all',np.ones_like(buy))]:
            delta = pick(y[:,:,0],ai)-pick(y[:,:,1],bi)
            np.testing.assert_allclose(delta,gain,atol=1.e-13)
            same = y[:,:,0].min(-1)-y[:,:,1].min(-1)
            useful = mask&(gain>1.e-5)
            first_right = y[:,:,0].argmin(-1)==ai
            table = dict(n=count(mask),changed=count(mask&(ai!=bi)),
                         best_at_T=count(mask&first_right),
                         best_at_TT=count(mask&(y[:,:,1].argmin(-1)==bi)),
                         useful=count(useful),
                         useful_with_correct_first_choice=count(useful&first_right),
                         useful_at_width_3=count(useful&(d['x'][...,0]==3)),
                         useful_if_every_action_optimal=count(mask&(same>1.e-5)),
                         best_gain_if_every_action_optimal=float(same[mask].max()) if mask.any() else None,
                         gain_if_every_action_optimal=float(same[mask].sum()/mask.size),
                         forecast_per_case=float(forecast[mask].mean()) if mask.any() else None,
                         observed_per_case=float(gain[mask].mean()) if mask.any() else None,
                         repeat_value=float(gain[mask].sum()/mask.size),
                         retain_first=float((gain-effect)[mask].sum()/mask.size),
                         reconsider=float(effect[mask].sum()/mask.size),
                         rescued=count(mask&(effect>1.e-10)&(gain<=1.e-5)),
                         clear_win=count(mask&(effect>1.e-10)&(gain>1.e-5)),
                         clear_loss=count(mask&(effect< -1.e-10)&(gain< -1.e-5)))
            result[tag] = table
        return result
    h = {}
    for hi,label in enumerate(('one','six')):
        h[label] = decision(one[:,:,hi],two[:,:,hi],choose[:,:,1,hi],repeat[:,:,1,hi],
                            gains[:,:,1,hi],period[:,:,:,hi],q['gate'][:,:,hi])
    components = {}
    buy = choose[:,:,1,1]
    for k,f in [('current',.8),('old',.2),('mac',5.e-10)]:
        arr = d[k].mean(-1)
        v = pick(arr[:,:,2],one[:,:,1])-pick(arr[:,:,4],two[:,:,1])
        components[k] = float((buy*v*f).mean())
    np.testing.assert_allclose(sum(components.values()),h['six']['ordered']['repeat_value'],atol=1.e-12)
    sensitivity = {}
    for key,first,last in [('cheap_to_expensive',choose[:,:,0],choose[:,:,2]),
                           ('short_to_long',choose[:,:,:,0],choose[:,:,:,1])]:
        sensitivity[key] = np.bincount((2*first+last).ravel(),minlength=4).reshape(2,2).tolist()
    h.update(components=components,sensitivity=sensitivity)
    return h


if __name__=='__main__':
    print(json.dumps(describe(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
