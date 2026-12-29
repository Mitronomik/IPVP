"""Reproduce the sample size calculation using D-routing-05 exclusively."""
import hashlib
import json
import numpy as np
from route6 import FIFTH, prior, compact, take, match, verify_sources


def compute():
    verify_sources()
    folder = FIFTH / 'results'
    manifest = (FIFTH / 'SHA256SUMS').read_text().splitlines()
    for path in folder.glob('*.npz'):
        assert hashlib.sha256(path.read_bytes()).hexdigest()+'  results/'+path.name in manifest
    z = prior.read(folder)
    old = prior.v.stack([compact({k: a[i] for k, a in z.items()}) for i in range(48)])
    choice = old['decision'][...,1,0]
    base = old['decision'][...,1,2]
    alt = old['candidate'][...,1]
    kind, cost, mse = old['kind'], old['cost'], old['mse']
    p = match(kind, cost, mse, base, alt, choice)[0]
    pairs = kind == 1
    gain = take(mse, base)-take(mse, alt)
    eligible = pairs & (choice != base) & (p > 0) & (p < 1)
    events = (eligible & (abs(gain) > 1e-10)).sum(axis=(1, 2))
    changes = ((choice != base)*gain - p*gain)[pairs].reshape(48, 96).mean(1)
    sd = changes.std(ddof=1)
    plans = []
    for n in (144,168,192):
        rng = np.random.default_rng([7100001,960])
        trial = rng.choice(events, (50000,n)).sum(1)
        plans.append(dict(n=n, expected=n*events.mean(), fraction=(trial>=10).mean(),
                          halfwidth=1.96*sd/np.sqrt(n)))
    chosen = next(p['n'] for p in plans if p['fraction'] >= .95)
    return dict(previous_counts=events.tolist(), previous_sd=sd, plans=plans, n=chosen)


if __name__ == '__main__':
    print(json.dumps(compute(), indent=2, allow_nan=False))
