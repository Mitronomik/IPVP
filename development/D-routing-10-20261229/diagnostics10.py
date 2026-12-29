"""Exploratory attribution on recorded decisions. No additional fitting or threshold changes."""
import argparse
from pathlib import Path
import json
import numpy as np
from route10 import read, take, EPS, reporter, OVER, MODES, match


def describe(z):
    pair = z['kind']==1
    picks = z['decision'][...,1,:]
    sel, h, v, k = (picks[...,j] for j in (3,4,5,10))
    err = np.take_along_axis(z['mse'],picks,-1)
    fee = .003*(np.take_along_axis(z['cost'],picks,-1)+OVER)/1e6
    loss = err+fee
    allowed = (v!=h)&pair
    shift = err[...,5]-err[...,4]
    p,q,d0 = [z[key] for key in ('p','q','d0')]
    n = len(pair)
    report = reporter(n)
    groups = dict(both_keep=(sel==h)&(k==h), only_K_keeps=(sel==v)&(k==h),
                  both_veto=(sel==v)&(k==v))
    assert np.all(sum(mask.astype(int) for mask in groups.values())[allowed]==1)

    def partition(mask):
        mask = allowed & mask
        changed = mask & (abs(shift)>EPS)
        count = int(mask.sum())
        def avg(value):
            return float(value[mask].mean()) if count else None
        return dict(n=count, better=int((shift[mask]>EPS).sum()),
            worse=int((shift[mask]<-EPS).sum()), unchanged=int((abs(shift[mask])<=EPS).sum()),
            p_mean=avg(p), p_doubled_mean=avg(np.minimum(1.,2.*p)),
            effect_frequency=avg(abs(shift)>EPS),
            conditional_harm_probability=float(q[changed].mean()) if changed.any() else None,
            conditional_harm_frequency=float((shift[changed]<-EPS).mean()) if changed.any() else None,
            predicted_K_risk=avg(p*q*d0), predicted_Q_risk=avg(np.minimum(1.,2.*p)*q*d0),
            observed_clipped_harm=avg((-shift).clip(0,.1)), observed_harm=avg((-shift).clip(min=0)),
            observed_benefit=avg(shift.clip(min=0)),
            gain_H_over_V_excluding_choice_fee=avg(shift+fee[...,5]-fee[...,4]+
                                                    .003*(OVER[4]-OVER[5])/1.e6))

    out = dict(status='exploratory',breakdown={key:partition(mask) for key,mask in groups.items()},
               contrasts={}, timing={}, constant_sign={})
    for key,i,j in (('Q_H',3,4),('K_H',10,4),('Q_K',3,10)):
        diff = err[...,j]-err[...,i]
        saved = fee[...,j]-fee[...,i]
        delta = (diff+saved)[pair].reshape(n,-1)
        means = delta.mean(1)
        leave = (means.sum()-means)/(n-1)
        positive = diff.clip(min=0)[pair]
        negative = (-diff).clip(min=0)[pair]
        assert abs(positive.mean()-negative.mean()+saved[pair].mean()-means.mean())<1.e-13
        out['contrasts'][key] = dict(improvement=report(positive), worsening=report(negative),
            fee_savings=report(saved[pair]), observed=report(delta),
            clipped=report((diff.clip(-.1,.1)+saved)[pair]),
            leave_one_out_min=float(leave.min()), leave_one_out_max=float(leave.max()),
            leave_one_out_positive=int((leave>0).sum()))
    for name,i in (('Q',3),('K',10)):
        choice = picks[...,i]
        # Hold price for the scoring operation fixed to isolate the q channel.
        adj = np.minimum(1.,2.*p) if name=='Q' else p
        control = np.where(adj*z['q0']*d0>.002,v,h)
        assert np.all((control==v)|(control==h))
        control_err = take(z['mse'],control)
        control_fee = .003*(take(z['cost'],control)+OVER[i])/1.e6
        different = pair&(choice!=control)
        positive = control_err-err[...,i]
        out['constant_sign'][name] = dict(
            net=float((control_err+control_fee)[pair].mean()),
            switched=int((pair&(control!=v)).sum()),
            different=int(different.sum()),
            better=int((different&(positive>EPS)).sum()),
            worse=int((different&(positive<-EPS)).sum()),
            gain=report((control_err+control_fee-loss[...,i])[pair]),
            mse_gain=report(positive[pair]),fee_savings=report((control_fee-fee[...,i])[pair]))
        frac,best,_ = match(z['kind'],z['cost'],z['mse'],v,h,choice)
        moving = allowed & (frac>0) & (frac<1)
        optimal = np.where(best,h,v)
        hypothetical = take(z['mse'],optimal)+.003*(take(z['cost'],optimal)+OVER[i])/1.e6
        out['timing'][name] = dict(accepted=partition(moving&(choice==h)),
            blocked=partition(moving&(choice==v)),
            oracle_over={k:report((loss[...,MODES.index(k)]-hypothetical)[pair])
                         for k in ('H','V','U','S')})
    return out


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
