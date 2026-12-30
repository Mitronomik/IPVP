import unittest
import numpy as np
import torch
import time4 as t


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.raw=t.draw(884203,5,160,True)

    def test_long_matches_short_within_window(self):
        a,b=self.raw['history']%4,self.raw['history']//4
        _,l,r=t.features(self.raw['history'])
        for index,h in enumerate(self.raw['history']):
            for length,v in ((12,l),(3,r)):
                hist=h[-length:]
                pos,bit=hist%4,hist//4
                good=np.array([np.sum((pos==j)&(bit==1)) for j in range(4)])
                bad=np.array([np.sum((pos==j)&(bit==0)) for j in range(4)])
                score=good*np.log(.8/.03)+bad*np.log(.2/.97)
                age=np.array([max([k+1 for k,c in enumerate(pos) if c==j] or [0]) for j in range(4)])
                self.assertEqual(min(range(4),key=lambda j:(-score[j],age[j],j)),v[index])

    def test_identical_archive_until_shift(self):
        d=self.raw
        for i,k in enumerate(d['onset']):
            s,c=d['history'][2*i:2*i+2]
            self.assertTrue(np.array_equal(s[:k],c[:k]))
            self.assertEqual(s[k]%4,c[k]%4)
            self.assertNotEqual(d['phase'][2*i],d['phase'][2*i+1])
        offsets=(d['sensor']-d['phase'])%4
        np.testing.assert_array_equal(offsets[::2],offsets[1::2])

    def test_only_bought_readings(self):
        x,a,y,raw=t.observe(884203,819)
        self.assertTrue((raw['observed'][a==0]==-1).all())
        self.assertTrue((raw['observed'][a==1]>=0).all())
        d=t.draw(884203,1,819,False)
        l=t.features(raw['history'])[1]
        np.testing.assert_array_equal(y,np.where(a,d['sensor'],l)==d['phase'])

    def test_action_precedes_hidden_data(self):
        _,weights=t.fit(884203,640,6)
        weights.update(t.calibrate(884203,320))
        d=t.evaluate(884203,160,weights)
        mask=d['long']==d['recent']
        np.testing.assert_array_equal(np.where(mask,d['checks'][:,1],d['checks'][:,0]),d['actions'][:,0])
        from unittest.mock import patch
        altered={**self.raw,'phase':(self.raw['phase']+1)%4,'sensor':(self.raw['sensor']+2)%4}
        with patch.object(t,'draw',return_value=altered):
            again=t.evaluate(884203,160,weights)
        for k in ('actions','checks','scores'):
            np.testing.assert_array_equal(d[k],again[k])

    def test_intervention_is_message_only(self):
        torch.manual_seed(101)
        net=t.network()
        x,l,r=t.features(self.raw['history'])
        before=x.copy()
        p0=t.score(net,x,0)
        altered=x.copy()
        altered[:,-1]=0
        with torch.no_grad():
            rebuilt=torch.sigmoid(net(torch.from_numpy(altered))).numpy()
        np.testing.assert_array_equal(x,before)
        np.testing.assert_array_equal(p0,rebuilt)

    def test_equal_budget_expectation(self):
        _,w=t.fit(884203,640,6)
        w.update(t.calibrate(884203,320))
        d=t.evaluate(884203,160,w)
        rows,metrics,cost=t.summarize(884203,d)
        v=t.payoff(d,d['long'])
        agree=d['long']==d['recent']
        for k,m in (('agree',agree),('conflict',~agree)):
            q=d['actions'][m,0]
            reward=np.array([np.where(np.roll(q,i),v[m,1],v[m,0]).mean() for i in range(len(q))])
            row=next(r for r in rows if r['stratum']==k)
            self.assertAlmostEqual(row['net_random'],reward.mean())


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
