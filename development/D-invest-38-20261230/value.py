"""Post-result finite-horizon control. Expected discounted extrinsic reward only."""
from fractions import Fraction as F
from functools import lru_cache
gamma=F(23,25)
@lru_cache(None)
def Q(mass,n,possible_return=False):
    if n==0:return (F(0),)*3
    qs=[]
    for i,w in enumerate(mass):
        p=F(w,sum(mass))
        v=p
        if n>1:
            win=tuple(v*2 if j==i else v for j,v in enumerate(mass))
            lose=tuple(0 if j==i else v for j,v in enumerate(mass))
            future=(1+p)/2*max(Q(win,n-1))
            if p<1:future+=(1-p)/2*max(Q(lose,n-1))
            if possible_return:
                future=(future+max(Q((1,0,0),n-1)))/2
            v+=gamma*future
        qs.append(v)
    return tuple(qs)
for label,mass,n,can_return in [('B',(4,1,1),4,True),('Stay',(8,1,1),3,False),('known',(1,0,0),3,False)]:
    result=Q(mass,n,can_return)
    assert result[0]>result[1]==result[2]
    print(label,'Q for q (or known), alternative, gap',*(str(z)+' = '+str(float(z)) for z in [*result[:2],result[0]-result[1]]))
