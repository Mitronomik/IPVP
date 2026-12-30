"""Descriptive decomposition after primary scoring. The preregistered verdict is unchanged."""
import argparse
import json
from pathlib import Path
import numpy as np
from route7 import read, distinct, take, match, EPS, LEFT, RIGHT, reporter


def describe(z):
    pair = z['kind']==1
    cost, mse = z['cost'],z['mse']
    p, g = z['prob'][pair],z['conditional'][pair]
    y = mse[pair][:,LEFT]-mse[pair][:,RIGHT]
    active = distinct(z['ids'][pair])
    event = abs(y)>EPS
    h, base = (z['decision'][...,1,i] for i in (0,5))
    alt = z['candidate'][...,1]
    frac, best, _ = match(z['kind'], cost, mse, base, alt, h)
    actual = take(mse,base)-take(mse,h)
    potential = take(mse,base)-take(mse,alt)
    gain = (actual-frac*potential)[pair]
    # The estimate near zero merits checking numerical sensitivity. No new decisions.
    n = len(z['kind'])
    paired = gain.reshape(n,96).mean(1)
    rng = np.random.default_rng([9100001,973])
    stream = []
    for _ in range(100):
        resample = rng.integers(56,size=(2000,3,56)) + 56*np.arange(3)[None,:,None]
        stream.append(paired[resample].mean((1,2)))
    draws = np.concatenate(stream)
    assert np.isclose(gain.mean(),reporter(n)(gain)['mean'])
    extra = dict(draws=len(draws),ci95=np.percentile(draws,[2.5,97.5]).tolist(),
                 mean=float(gain.mean()),nonpositive=float((draws<=0).mean()))
    out = {'status':'exploratory','permutation_resampling':extra}
    def group(mask):
        changed = mask & event
        ok = changed & (y*g>0)
        return dict(n=int(mask.sum()),changed=int(changed.sum()),
                    observed_rate=float(event[mask].mean()),predicted_rate=float(p[mask].mean()),
                    correct_sign=int(ok.sum()),wrong_sign=int((changed & (y*g<0)).sum()),
                    gain_vs_constant_brier=float(((event[mask]-z['prior'][pair][mask])**2-
                                                 (event[mask]-p[mask])**2).mean()))
    for i,name in enumerate(('RJ','RS','JS')):
        out[name] = group(active & (np.arange(3)==i))
    out['distinct'] = group(active)
    for lower,upper in [(0,.025),(.025,.1),(.1,.25),(.25,1.01)]:
        out[str(lower)] = group(active & (p>=lower) & (p<upper))
    directional = np.zeros((*g.shape[:1],3,3))
    directional[:,LEFT,RIGHT] = g
    directional[:,RIGHT,LEFT] = -g
    advantage = directional[np.arange(len(g)),base[pair],alt[pair]]
    delta = potential[pair]
    switched = h[pair]!=base[pair]
    qualified = alt[pair]!=base[pair]
    for name,mask in [('candidate',qualified),('switch',switched),
                      ('held',qualified & ~switched),('switched_nonpositive_g',switched & (advantage<=0)),
                      ('switched_positive_g',switched & (advantage>0))]:
        improve = mask & (delta>EPS)
        harm = mask & (delta< -EPS)
        out[name] = dict(n=int(mask.sum()),improved=int(improve.sum()),harmed=int(harm.sum()),
            correct_direction=int(((advantage*delta>0) & (improve | harm)).sum()),
            mse_gain=float(delta[improve].sum()),mse_damage=float(-delta[harm].sum()),
            contribution_per_pair=float(delta[mask].sum()/len(delta)))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    body = json.dumps(describe(read(args.folder)),indent=2,allow_nan=False)+'\n'
    path = args.folder.parent/'diagnostics.json'
    if args.write:
        with path.open('x') as out:
            out.write(body)
    assert path.read_text()==body
    print(body,end='')
