"""Small deterministic tests. No evaluation seed or training run is used here."""
import unittest
import numpy as np
import time9 as m
import rule


class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.torch.set_num_threads(1)
        with np.load(m.old.PREV/'results'/'weights_840301.npz',allow_pickle=False) as z:
            gate = m.prior.restore(z,'agent')
        with np.load(m.EIGHT/'results'/'weights_880801.npz',allow_pickle=False) as z:
            cls.nets = {p:m.restore(z,p) for p in m.NETS}
        cls.d = m.worlds(899909,gate)
        m.evaluate(cls.d,cls.nets)

    def test_paired_worlds(self):
        d = self.d
        self.assertEqual(d['action'].shape,(3,3,6,64,192))
        for name in ('A','B'):
            x = d[name]
            self.assertTrue(np.array_equal(x[1],np.where(d['strong_mask'],x[0],x[2])))
            for pay in (d['buy'],~d['buy']):
                quota = ((x==d['phase'])&pay).reshape(3,4,16,192).sum(2)
                self.assertTrue(np.all(quota==6))

    def test_switch_times_and_windows(self):
        d = self.d
        addr = m.roles(d)
        for i in range(len(d['times'])):
            for j,expected in enumerate([[],[d['S'][i]],d['times'][i]]):
                observed = np.flatnonzero(np.diff(addr[j,i]))+1
                np.testing.assert_array_equal(observed,expected)
        for j,t in enumerate(d['times'][0],1):
            masks = m.windows(d,'triple')
            np.testing.assert_array_equal(np.flatnonzero(masks[f'early{j}'][0]),t+np.arange(12))
            np.testing.assert_array_equal(np.flatnonzero(masks[f'late{j}'][0]),t+16+np.arange(12))

    def test_rule_matches_stage_08(self):
        for j in range(3):
            for mode in (0,1):
                act, _ = rule.play(self.d,j,bool(mode))
                np.testing.assert_array_equal(act,self.d['action'][j,mode,2])

    def test_no_current_data(self):
        # Alter all current and future observations, holding ties and payments fixed.
        d = self.d
        t = 88
        altered = {k:v.copy() for k,v in d.items()}
        for k in ('A','B','L','phase'):
            altered[k][...,t:] = (d[k][...,t:]+1+(k in ('A','B')))%4
        altered['confidence'][:,t:] = 1-d['confidence'][:,t:]
        m.evaluate(altered,self.nets)
        np.testing.assert_array_equal(d['action'][...,:t+1],altered['action'][...,:t+1])
        self.assertTrue(np.any(d['action'][...,t+1:]!=altered['action'][...,t+1:]))

    def test_blind_invariant_to_confidence(self):
        d = dict(self.d,confidence=1-self.d['confidence'])
        acts = m.roll(d,'blind',self.nets['blind'])
        np.testing.assert_array_equal(acts,self.d['action'][:,:,1])

    def test_unchosen_observation_invisible(self):
        d = self.d
        for p,tag in enumerate(m.POLICIES[:3]):
            # Only change the unobserved address in the stable condition.
            modified = dict(d,A=d['A'].copy(),B=d['B'].copy())
            chose_A = d['action'][:,0,p]==d['start'][:,None]
            for name,mask in [('A',~chose_A),('B',chose_A)]:
                modified[name][mask] = (d[name][mask]+1)%4
            actions = m.roll(modified,tag,self.nets.get(tag))
            np.testing.assert_array_equal(actions[:,0],d['action'][:,0,p])

    def test_oracles_stable(self):
        _,lines = m.summarize(899909,self.d)
        for i in range(0,len(lines),3):
            self.assertEqual(len({r['expected_coin'] for r in lines[i:i+3]}),1)

    def test_separate_decisions(self):
        fake = []
        for seed in m.SEEDS:
            for w in m.WORLDS:
                for mode in m.MODES:
                    r = dict(seed=seed,world=w,mode=mode,passed=True,gain=.01,rate_A=.6,
                             vs_balanced=.01,vs_blind=.01,late=.62,before=.62,recovery=.2)
                    if w=='null':
                        r.update(gain=0.,rate_A=.5)
                    for j in '123':
                        r['late'+j] = .64
                        r['recovery'+j] = .17
                    if w=='weak':
                        r.update(vs_balanced=-.001,late3=.50)
                    fake.append(r)
        s = m.combine(fake)
        self.assertTrue(s['primary'] and s['replication'] and s['null_ok'])
        self.assertFalse(s['uniform'] or s['adaptation']['weak'])
        self.assertTrue(s['adaptation']['strong'])
        self.assertEqual(s['comparison']['weak']['single'],'balanced')
        for r in fake:
            if r['world']=='null' and r['mode']=='triple':
                r['gain'] = .0031
        s = m.combine(fake)
        self.assertFalse(s['primary'] or s['replication'] or s['null_ok'] or any(s['adaptation'].values()))
        self.assertEqual(s['comparison']['weak']['single'],'blocked')


if __name__=='__main__':
    unittest.main()
