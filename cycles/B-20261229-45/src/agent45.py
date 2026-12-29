"""Public observations, acquired feedback and two economic decisions."""
import sys
from pathlib import Path
import numpy as np

cycles = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(cycles/'B-20261229-42/src'))
from agent42 import initialize, forward, step

SCALE = np.array([16., 40.])
CHECK_SCALE = 50.


def archive(groups):
    return (groups.astype(float) - [24, 40, 40, 40]) / [6, 4, 4, 4]


def evidence(groups, receipt):
    return np.column_stack([archive(groups), receipt >= 0, np.maximum(receipt, 0)/4.])


def offer(groups, price):
    return np.column_stack([archive(groups), (price-.05)/.025])


def predict(net, groups, receipt):
    return forward(net, evidence(groups, receipt))[0] / SCALE


def train_batch(nets, opt, phase, groups, receipt, price, extra, final, lr):
    # Exploration paid for both. The reserve is deterministic.
    y = final / 32. - .75
    gross = y.mean(1) * (extra >= 18)
    missing = np.full(len(groups), -1)
    if phase == 0:
        x = np.vstack([evidence(groups, missing), evidence(groups, receipt)])
        targets = np.column_stack([gross, y.prod(1)]) * SCALE
        targets = np.tile(targets, (2, 1))
    else:
        pre = predict(nets[0], groups, missing)[:, 0]
        post = predict(nets[0], groups, receipt)[:, 0]
        change = (post > price).astype(float) - (pre > price)
        targets = (change * (gross - price))[:, None] * CHECK_SCALE
        x = offer(groups, price)
    out, cache = forward(nets[phase], x)
    delta = out-targets
    step(nets[phase], opt, cache, delta/len(x), lr)
    return np.mean(delta**2, axis=0)


def act(nets, groups, price, fee, read_pairs, mode='free'):
    price = np.broadcast_to(price, (len(groups),))
    check = forward(nets[1], offer(groups, price))[0][:, 0] / CHECK_SCALE
    ask = check > fee
    if mode in ('never', 'always'):
        ask[:] = mode == 'always'
    receipt = np.full(len(groups), -1)
    pre = predict(nets[0], groups, receipt)
    if ask.any():
        receipt[ask] = read_pairs(ask)
    post = predict(nets[0], groups, receipt)
    buy = post[:, 0] > price
    return np.column_stack([check, ask, receipt, pre, post, buy]).astype('float32')
