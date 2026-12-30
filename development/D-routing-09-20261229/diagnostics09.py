"""Exploratory breakdowns of the main panel. No refit or change of criteria."""
import argparse
import json
from pathlib import Path
import numpy as np
from route9 import read, take, EPS, reporter, OVER, MODES, match


def describe(z):
    pair = z['kind']==1
    choices = z['decision'][...,1,:]
    sel,h,base = (choices[...,k] for k in (0,4,5))
    allowed = h!=base
    shift = take(z['mse'],base)-take(z['mse'],h)
    p,q,d0,b0 = [z[key] for key in ('p','q','d0','b0')]
    benefit, harm = p*(1.-q)*b0, p*q*d0
    err = np.take_along_axis(z['mse'],choices,-1)
    fee = .003*(np.take_along_axis(z['cost'],choices,-1)+OVER)/1e6
    loss = err+fee
    def describe_subset(mask):
        mask = pair & allowed & mask
        def avg(a):
            return float(a[mask].mean()) if mask.any() else None
        return dict(n=int(mask.sum()),better=int((shift[mask]>EPS).sum()),
            worse=int((shift[mask]<-EPS).sum()),ties=int((abs(shift[mask])<=EPS).sum()),
            benefit_predicted=avg(benefit),benefit_clipped=avg(shift.clip(0,.1)),
            benefit_observed=avg(shift.clip(min=0)),harm_predicted=avg(harm),
            harm_clipped=avg((-shift).clip(0,.1)),harm_observed=avg((-shift).clip(min=0)),
            more_than_point_one=int((abs(shift[mask])>.1).sum()),
            net_predicted=avg(benefit-harm), net_observed=avg(shift),
            mean_fee_change_excluding_overhead=avg(fee[...,4]-fee[...,5]-
                                                   .003*(OVER[4]-OVER[5])/1.e6))
    result = dict(status='exploratory',all_H=describe_subset(allowed),
                  accepted=describe_subset(sel==h),blocked=describe_subset(sel==base),
                  contrasts={},timing={})
    report = reporter(len(pair))
    for name in ('H','Q','K','F','B'):
        j = MODES.index(name)
        other = choices[...,j]
        delta = err[...,j]-err[...,0]
        saved = fee[...,j]-fee[...,0]
        assert np.all((other==h)|(other==base))
        result['contrasts'][name] = dict(
            X_only=describe_subset((sel==h)&(other==base)),
            other_only=describe_subset((sel==base)&(other==h)),
            X_gain_clipped=report((delta.clip(-.1,.1)+saved)[pair]),
            X_gain_on_larger_deltas=report(((delta+saved)*(abs(delta)>.1))[pair]),
            other_gain_vs_H=report((loss[...,4]-loss[...,j])[pair]))
    for name in ('X','Q','K','F','B'):
        pick = choices[...,MODES.index(name)]
        frac,_,groups = match(z['kind'],z['cost'],z['mse'],base,h,pick)
        moved = allowed & pair & (frac>0) & (frac<1)
        result['timing'][name] = dict(**groups,
            accepted=describe_subset(moved & (pick==h)),
            blocked=describe_subset(moved & (pick==base)),
            gain=report((((pick!=base)-frac)*shift)[pair]))
    # These contrasts concern the earlier threshold policy, not the primary rule X.
    result['Q_over'] = {name:report((loss[...,MODES.index(name)]-
                                    loss[...,MODES.index('Q')])[pair])
                        for name in ('K','U','V','S')}
    return result


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('folder',type=Path)
    args.add_argument('--write',action='store_true')
    a = args.parse_args()
    body = json.dumps(describe(read(a.folder)),indent=2,allow_nan=False)+'\n'
    path = a.folder.parent/'diagnostics.json'
    if a.write:
        with path.open('x') as out:
            out.write(body)
    assert path.read_text()==body
    print(body,end='')
