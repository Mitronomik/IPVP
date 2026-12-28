"""Exact utility oracle at the four matched archives, independent of world.py."""
from fractions import Fraction as R
from functools import cache
from itertools import product
import csv
def likelihood(p,k):return p**k*(1-p)**(10-k)
def check(s,row):
    fast,slow=R(15,100),R(94,100)
    C=[fast,slow]
    q=[R(3,10),R(1,10),R(1,2)]
    years=[i**s*(1-i)**(6-s) for i in C]
    arch=[R(1),R(1,2),R(1,2)]
    for k in row:
        arch[0]*=likelihood(q[0],k)
        m=(likelihood(q[1],k)+likelihood(q[2],k))/2
        for i in (1,2):arch[i]*=m
    @cache
    def best(t,w,f):
        if t==8:return R(0)
        x,y=costs(t,w,f)
        return min(x,y)
    def costs(t,w,f):
        # unnormalised probability of this specific observation sequence
        mass=[sum(yi*c**t for yi,c in zip(years,C))*ai*(1-p)**w*p**f for ai,p in zip(arch,q)]
        return (sum(mass)*R(27,100)+best(t+1,w,f),
                sum(m*p for m,p in zip(mass,q))+best(t+1,w+1,f)+best(t+1,w,f+1))
    v=sum(years)*sum(arch)
    a,b=costs(0,0,0)
    return [years[1]/sum(years),sum(arch[1:])/sum(arch),a/v,b/v,(a-b)/v]
if __name__=='__main__':
    out=csv.writer(__import__('sys').stdout)
    out.writerow(['continued','f1','f2','f3','pr_long','pr_persistent','A','B','difference','display'])
    for s,r in product((6,0),((0,2,7),(3,3,3))):
        x=check(s,r)
        out.writerow([s,*r,*x,float(x[-1])])
