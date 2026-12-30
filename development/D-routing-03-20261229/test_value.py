import unittest
import numpy as np
from value03 import select,life,stack,RATES,restore,deploy,world,library,sources
from run_value import aggregate


class Trial(unittest.TestCase):
    def test_price(self):
        cost=np.array([1000000,500000,800000])
        value=np.array([0.,-.001,.0005])
        self.assertEqual(select(value,cost,0),2)
        self.assertEqual(select(value,cost,.012),1)
        self.assertEqual(select(np.zeros(3),cost,0),0)

    def test_off_protocol(self):
        sources()
        z=stack([life(s,0) for s in (777911,778911,779911)])
        s=aggregate(z)
        self.assertTrue(len(s['criteria'])==11)
        for t in s['panels']:
            self.assertLessEqual(t['policies']['oracle']['net_pair'],t['policies']['V']['net_pair'])
        seed=int(z['seeds'][0,5])
        words=library(seed)
        ranker,model=restore(z,0)
        rows,_=world(seed,words,True)
        x,y=rows[0][2:4]
        with self.assertRaises(ValueError):
            deploy(words,x,y,ranker,model,0.)
        costs=[]
        for j,t in enumerate(RATES):
            route,_,cost=deploy(words,x[:48],y[:48],ranker,model,t)
            self.assertEqual(route,z['decision'][0,0,0,j,0])
            self.assertEqual(cost,z['cost'][0,0,0,route])
            costs.append(cost)
        self.assertEqual(costs,sorted(costs,reverse=True))


if __name__=='__main__':
    unittest.main()
