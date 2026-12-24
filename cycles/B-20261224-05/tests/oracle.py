"""Finite exact dynamic program and independent open-loop enumeration."""
from fractions import Fraction as F
from itertools import product
from functools import lru_cache

@lru_cache(None)
def dynamic(prices,l=0,r=0):
    if not prices:return F(1,2)
    a=F(2,5*2**l);b=F(2,5*2**r)
    p=a+b+F(1,5)
    opts=[dynamic(prices[1:],l,r)]
    for j,u in enumerate([a,b]):
        hit=u/(2*p)
        rest=dynamic(prices[1:],l+int(j==0),r+int(j==1))
        opts.append(hit+(1-hit)*rest-prices[0])
    return max(opts)

def exhaustive(prices):
    best=0.
    for seq in product((0,1,2),repeat=len(prices)):
        value=0.
        for working,prob in [(0,.2),(1,.4),(2,.4)]:
            reach=prob
            for j,a in enumerate(seq):
                if a:
                    value-=reach*float(prices[j])
                    if a==working:
                        value+=reach*.5
                        reach*=.5
            value+=.5*reach
        best=max(best,value)
    return best
if __name__=='__main__':
    lo=F(1,25);hi=F(8,25)
    for p in [(lo,)*8,(lo,)*3+(hi,)*2+(lo,)*3,(hi,)*8,(lo,)*3]:
        v=dynamic(p);e=exhaustive(p)
        print('fees',tuple(map(float,p)),v,float(v),'exhaustive',e)
        assert abs(float(v)-e)<1e-10
    for p in [(lo,)*12,(lo,)*8,(F(1,50),)*8,(F(1,10),)*8]:
        print('horizon',len(p),'fee',float(p[0]),'optimum',float(dynamic(p)))
    assert dynamic((hi,)*8)==F(1,2)
