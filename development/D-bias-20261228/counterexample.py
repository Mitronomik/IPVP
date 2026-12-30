"""Post-result design check, hypothetical extra control, no evaluation of networks."""
from fractions import Fraction as F
from functools import lru_cache
import csv
@lru_cache(None)
def solve(w,f,h):
    odds=F(9,5)**w*F(1,5)**f
    q=F(1,2)-F(2,5)*odds/(1+odds)
    known=F(27,100)
    if h==1:return known,q
    return (known+min(solve(w,f,h-1)),
            q+(1-q)*min(solve(w+1,f,h-1))+q*min(solve(w,f+1,h-1)))
with open('results/counterexample.csv','w') as stream:
    writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(['horizon','known','unknown','unknown_minus_known','best_first'])
    for h in range(1,9):
        x,y=solve(0,0,h)
        writer.writerow([h,x,y,float(y-x),'unknown' if y<x else 'known'])
assert solve(0,0,1)[0]<solve(0,0,1)[1] and solve(0,0,8)[0]>solve(0,0,8)[1]
