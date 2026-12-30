"""Synthetic paths only, no saved experimental data required."""
import unittest
import numpy as np

import audit24
from route24 import PANELS, MODES, WORLDS, adjust, analyze, comparisons, paired, validate

def toy(panel):
    # Full and EMA always choose A here. Only A agrees with the next cue.
    base, lo, hi, left, right, good = PANELS[panel]
    seeds = np.array([(s,i) for s in range(base, base+4) for i in range(32)])
    bounds = np.array([(lo+i%(hi-lo+1),left+i%(right-left+1)) for i in range(128)])
    shape = (128,12,48)
    quick = np.zeros(shape,dtype="i1")
    diag = np.stack([quick, quick+1],axis=-1)
    cue = quick.copy()
    cue[:,:,0]=-1
    proposal = np.stack([quick-1,quick+1,quick+1,quick+7],axis=-1)
    proposal[:,:,0,1]=-1
    rel = np.full(shape+(3,), good)
    t = np.arange(48)
    active = (t >= bounds[:,:1]) & (t < bounds[:,1:])
    cause = quick.copy()
    for w in range(12):
        if w in (6,7):
            cause[:,w][active]=1
        reliable = (w % 2) ^ (active & (w in (2, 3, 10, 11)))
        for ch in range(2):
            high = (ch == reliable) & ~(active & (w in (8,9)))
            rel[:,w,:,ch+1] = np.where(high,good,1/3)
        if w in (4,5,10,11):
            rel[:,w,:,0][active]=1/3
    pred = np.broadcast_to(np.array([.7,.8,.6]), shape+(3,))
    route = np.zeros(shape+(12,),dtype="i1")
    route[:,:,::3,:] = 2
    route[...,7:9] = 0
    route[:,:,::3,2]=3
    route[:,:,3::6,3]=3
    action = np.zeros_like(route)
    action[..., :7]=1
    action[..., 9:]=1
    action[...,2]=7
    action[...,3]=1+(np.arange(48)//3 % 2)*6
    loss = np.zeros(shape+(9,))
    old = np.zeros_like(action)
    old[:,:,1:]=action[:,:,:-1]
    J = .0006*(route>=2)+.00025*(action!=old)
    return dict(seeds=seeds, bounds=bounds, width=np.full(128,3), modes=np.array(MODES),
                worlds=np.array(WORLDS), cue=cue, diag=diag, proposal=proposal, loc=quick,
                alarm=np.zeros(shape+(2,)),sigma=np.zeros(shape+(3,)),cause=cause,
                loss=loss,pred=pred,reliability=rel,route=route,action=action,J=J)


class TestRoute(unittest.TestCase):
    def test_constant_is_chance(self):
        for panel in PANELS:
            d = toy(panel)
            summary, raw = analyze(d, panel)
            self.assertEqual(summary["share"], dict(X=.5, C=.5, R=.5))
            self.assertEqual(audit24.verify(summary, raw, d, panel), (False, False))
            self.assertTrue((raw["spent"][:, :, 4:, 0] == 3).all())

    def test_switch_without_return(self):
        _, raw = analyze(toy("test"), "test")
        raw["right"][:, 2:4, 4, 0] = 3
        raw["right"][:, 2:4, 5, 0] = 0
        raw["wrong"][:, :2, 4, 0] = 0
        _, main, _, _ = comparisons(raw)
        self.assertTrue((main["switch"] == 1).all())
        self.assertTrue((main["return_gain"] == 0).all())
        self.assertTrue((main["recovered"] == -.5).all())
        raw["right"][:, 2:4, 4, 0] = 2
        raw["right"][:, 2:4, 5, 0] = 1
        self.assertTrue((comparisons(raw)[1]["return_gain"] == 0).all())

    def test_wrong_address_before_observation(self):
        d = toy("test")
        d["diag"][0, 2, 12, 1] = 2  # B differs but Full bought A.
        d["route"][0, 2, 15, 0] = 3
        with self.assertRaises(AssertionError):
            audit24.check_observations(d)
        d["diag"][0, 2, 12, 0] = 2
        audit24.check_observations(d)
        d["route"][0, 2, 12, 0] = 3
        with self.assertRaises(AssertionError):
            audit24.check_observations(d)

    def test_paid_schedule_and_price(self):
        for key, index, value in (("route", (5, 1, 3, 0), 0), ("route", (5, 1, 3, 4), 3),
                                  ("J", (5, 1, 16, 0), .00025)):
            d = toy("test")
            d[key][index] = value
            with self.assertRaises(AssertionError):
                validate(d, "test")
            with self.assertRaises(AssertionError):
                audit24.replay(d)

    def test_statistics(self):
        ids = np.repeat(np.arange(4), 32)
        positive = paired(np.ones(128), ids)
        zero = paired(np.zeros(128), ids)
        mixed = paired(np.repeat([.7, .8, -.01, -.02], 32), ids)
        self.assertFalse(adjust(dict(first=positive, second=zero, third=mixed)))
        self.assertTrue(positive["passed"])
        self.assertEqual(zero["holm"], 1.)
        self.assertLess(mixed["holm"], .05)
        self.assertFalse(mixed["passed"])
        rows = [dict(p=p, low=1., series=[1.]*4) for p in (.03, .025, .04)]
        adjust(dict(enumerate(rows)))
        np.testing.assert_allclose([r["holm"] for r in rows], [.075]*3)

    def test_reject_modified_report(self):
        d = toy("test")
        summary, raw = analyze(d, "test")
        summary["main"]["track"]["holm"] = 0.
        with self.assertRaises(AssertionError):
            audit24.verify(summary, raw, d, "test")


if __name__ == "__main__":
    unittest.main()
