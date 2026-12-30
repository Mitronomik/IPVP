import unittest
from policies import *
from score import audit
class Design(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(prob(0,0),Fraction(1,5))
        self.assertEqual(prob(1,0),Fraction(1,2))
        self.assertEqual(prob(2,0),Fraction(4,5))
        self.assertEqual(prob(0,1),Fraction(13,41))
        self.assertTrue(ENOUGH[0,BASE+26])
        self.assertFalse(ENOUGH[1,BASE+26])
    def test_choice(self):
        self.assertFalse(choose(.75))
        self.assertTrue(choose(.751))
    def test_copy(self):
        d={'order':np.tile([1,0,2],(N,6,1)), 'a':np.zeros((N,6,3),dtype='u1'),
           'law':np.zeros(N,bool),'err':np.zeros((N,6,3),bool)}
        d['err'][:,0,0]=True
        z=rollout(d,'copy','two')
        self.assertTrue((z['current'][:,2]==1).all())
        self.assertTrue((audit(d,z,'copy')[0][:,2]==BASE+13).all())
        z=rollout(d,'independent','two')
        self.assertTrue((z['current'][:,2]==0).all())
    def test_prechoice(self):
        d={'order':np.tile([1,0,2],(N,6,1)), 'a':np.zeros((N,6,3),dtype='u1'),
           'law':np.zeros(N,bool),'err':np.zeros((N,6,3),bool)}
        z=rollout(d,'independent','dp')
        d['err'][:,:,1:]=True
        z2=rollout(d,'independent','dp')
        for k in z: np.testing.assert_array_equal(z[k],z2[k])
        self.assertTrue((z['types'][:,0]==0).all())
