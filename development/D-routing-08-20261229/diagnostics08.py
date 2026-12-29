"""Exploratory analysis of selection effects after scoring. No new training."""
from pathlib import Path
import argparse
import json
import numpy as np
from route8 import read, take, EPS, reporter, OVER


def describe(z):
    pair = z['kind']==1
    actions = z['decision'][...,1,:]
    sel,qrule,h,base = (actions[...,k] for k in (0,2,4,5))
    alt = z['candidate'][...,1]
    shift = take(z['mse'],alt)-take(z['mse'],base)
    changed = np.abs(shift)>EPS
    harm = shift>EPS
    gain = shift< -EPS
    p,q,d,q0,d0 = [z[key] for key in ('p','q','d','q0','d0')]
    estimate = np.minimum(1.,2.*p)*q*d
    def avg(a,mask):
        return float(a[mask].mean()) if mask.any() else None
    def row(flag):
        mask = pair & flag
        use = mask & changed
        bad = mask & harm
        good = mask & gain
        def brier(y,x):
            return (y-x)**2
        return dict(n=int(mask.sum()),changes=int(use.sum()),harms=int(bad.sum()),
            benefits=int(good.sum()), risk_prediction=avg(estimate,mask),
            actual_clipped=avg(shift.clip(0,.1),mask),
            actual=avg(shift.clip(min=0),mask),
            sign_error=avg(brier(harm,q),use), sign_base=avg(brier(harm,q0),use),
            size_error=avg(brier(shift.clip(0,.1),d),bad),
            size_base=avg(brier(shift.clip(0,.1),d0),bad),
            positive_total=float(shift[bad].sum()),negative_total=float(-shift[good].sum()))
    result = dict(status='exploratory',H=row(h!=base),not_proposed_by_H=row((alt!=base)&(h==base)),
                  accepted=row(sel!=base),blocked=row(sel!=h),A_only=row((sel!=base)&(qrule==base)),
                  Q_only=row((qrule!=base)&(sel==base)))
    loss = np.take_along_axis(z['mse'],actions,-1)+.003*(
           np.take_along_axis(z['cost'],actions,-1)+OVER)/1e6
    report = reporter(len(pair))
    result['Q_over_H'] = report((loss[...,4]-loss[...,2])[pair])
    result['Q_over_U'] = report((loss[...,6]-loss[...,2])[pair])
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
