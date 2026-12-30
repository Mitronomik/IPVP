"""IPVP-D H17. Explicitly paid paired trial and continuation of an accepted expansion.

The default path learns at fixed width. No automatic purchase or growth. Inputs
are D0 data pairs. The caller owns the parent, which is never mutated in place.
"""
from copy import deepcopy
from dataclasses import dataclass
import numpy as np
from life17 import BUDGET, LR, READ, WRITE, RESERVE, d0, fee, pack, work


@dataclass(frozen=True)
class Report:
    current_F: float
    old_F: float
    current_G: float
    old_G: float
    charged: int


def check_batch(batch,size):
    x,y = batch
    if x.shape!=(size,10,4) or y.shape!=(size,10,2) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid D0 batch')


def validate(net):
    if net.n not in (3,6,9,12) or not np.isfinite(pack(net)).all():
        raise ValueError('Invalid parent')


class PaidTrial:
    """One local checkpoint. Passing it to advance does not imply acceptance."""
    def __init__(self,parent,training,current,old,rng):
        validate(parent)
        if parent.n>=12:
            raise ValueError('Width limit')
        for samples,n in [(training,16),(current,24),(old,16)]:
            check_batch(samples,n)
        self._width = parent.n
        self._start = pack(parent).copy()
        self._closed = False
        fixed = deepcopy(parent)
        expanded = parent.grow(3,rng,cap=12)
        baseline = fixed.loss(current)
        if not np.isfinite(baseline):
            raise ValueError('Nonfinite baseline')
        cost = d0.forecast_macs(fixed,current)
        for net in (fixed,expanded):
            for _ in range(2):
                cost += net.train(training,LR)
            cost += d0.forecast_macs(net,current)+d0.forecast_macs(net,old)
            validate(net)
        if cost!=fee(parent.n):
            raise ArithmeticError('Unexpected trial cost')
        self.report = Report(fixed.loss(current),fixed.loss(old),expanded.loss(current),expanded.loss(old),cost)
        self._expanded = expanded

    def _copy(self,parent,accept):
        if self._closed or self._width!=parent.n or not np.array_equal(self._start,pack(parent)):
            raise ValueError('Wrong parent or spent trial')
        return deepcopy(self._expanded if accept else parent)


def advance(parent,batch,*,trial=None,accept_growth=False):
    """Return a new RNN, MACs and working updates. No trial means fixed width.

    For a paid trial, acceptance is an explicit external decision. Rejection
    keeps the parent and pays for the completed trial. As in the matched H17
    panel, a trial reserves and charges 12k for checkpoint bookkeeping.
    """
    validate(parent)
    check_batch(batch,40)
    if type(accept_growth) is not bool or (accept_growth and trial is None):
        raise ValueError('Explicit decision and a paid trial required for growth')
    if trial is None:
        net,charge,reserve = deepcopy(parent),0,0
    else:
        if not isinstance(trial,PaidTrial):
            raise TypeError('Expected PaidTrial')
        net = trial._copy(parent,accept_growth)
        charge,reserve = fee(parent.n),READ+WRITE
    used,steps = work(net,batch,charge,reserve)
    validate(net)
    if used+charge+reserve>BUDGET:
        raise ArithmeticError('Budget exceeded')
    if trial is not None:
        trial._closed,trial._expanded = True,None
    return net,RESERVE+used+charge+reserve,steps
