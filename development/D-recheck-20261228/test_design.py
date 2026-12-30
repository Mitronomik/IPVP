import unittest
from experiment import *

class Design(unittest.TestCase):
    def test_features(self):
        m=np.array([list(range(8))*2],dtype='u1')
        for side in [0,1]:
            x=design(m,np.array([side]))[0]
            vals=[]
            for a in [side,1-side]:
                for k in K:
                    win=[int(v) for v in m[0,-k:] if v%2==a]
                    vals.extend([len(win)/k,sum(v//2%2 for v in win)/k,sum(v//4 for v in win)/k])
            np.testing.assert_array_equal(x,vals)
    def test_hidden(self):
        x=np.tile([0,1,1,0,0],(3,1))
        np.testing.assert_array_equal(picked(x,np.array([0,1,0])),[[0,1,1],[0,0,0],[0,1,1]])
        altered=x.copy()
        altered[:,3:]=1
        np.testing.assert_array_equal(picked(x,np.zeros(3)),picked(altered,np.zeros(3)))
    def test_windows(self):
        from analyze import latency
        a=np.zeros((N,T))
        a[:,100]=1
        self.assertTrue(np.all(latency(a,np.full(N,50),np.full(N,100))==T))
        self.assertTrue(np.all(latency(a,np.full(N,100),np.full(N,110))==0))
    def test_short_rule(self):
        x=np.ones((2,208,5),dtype='u1')
        np.testing.assert_array_equal(rule(x)[0],np.arange(T)//8%2)
if __name__=='__main__':
    unittest.main()
