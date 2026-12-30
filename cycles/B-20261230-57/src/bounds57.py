"""External post-freeze verification. Exact stored binary weights, real arithmetic."""
from fractions import Fraction as F
from functools import lru_cache
import csv
from run57 import ROOT,read,cohort

Q = 10**14


@lru_cache(None)
def tanh_bounds(z):
    p = abs(z)*2
    total = term = F(1)
    for k in range(1,300):
        term *= p/k
        total += term
        if p < k+2:
            tail = term*p/(k+1)/(1-p/(k+2))
            if tail*10**18 < total:
                break
    else:
        raise ArithmeticError
    lo = (total-1)/(total+1)
    hi = (total+tail-1)/(total+tail+1)
    if z<0:
        lo,hi = -hi,-lo
    return F((lo*Q)//1,Q),F(-((-hi*Q)//1),Q)


def bounds(w,left,right):
    lo,hi = list(w[32:]),list(w[32:])
    for i in range(8):
        a,b = sorted((x*w[i]+w[8+i] for x in (left,right)))
        v,u = tanh_bounds(a)[0],tanh_bounds(b)[1]
        for c in range(2):
            t = w[16+2*i+c]
            lo[c] += min(v*t,u*t)
            hi[c] += max(v*t,u*t)
    return lo,hi


def certify(w,seed,i=0,d=1):
    left,right = F(i,d),F(i+1,d)
    lo,hi = bounds(w,left,right)
    off = hi.index(min(hi))
    on = 1-off if left<F(1,16) or right>F(15,16) else -1
    margin = -hi[off]
    if on>=0:
        margin = min(margin,lo[on])
    if (margin*Q)//1>0:
        yield (seed,i,d,off,on,(margin*Q)//1)
    else:
        assert d<2**26
        for j in (2*i,2*i+1):
            yield from certify(w,seed,j,d*2)


def main():
    report = []
    for seed in cohort(ROOT):
        _,data = read(ROOT/f'artifacts/generator_{seed}.zip')
        w = tuple(map(F,map(float,data['learned_final'])))
        rows = list(certify(w,seed))
        assert rows[0][4]+rows[-1][4]==1
        assert sum(F(1,r[2]) for r in rows)==1
        report.extend(rows)
        print(seed,len(rows),'intervals, endpoint channels',rows[0][4],rows[-1][4],
              'guaranteed margin >=',min(r[-1] for r in rows),'/',Q)
        if seed==39200606:
            old = tuple(map(F,map(float,data['start'])))
            x,r = F(1,14),F(1,100000)
            low,_ = bounds(old,x-r,x+r)
            assert min(low)>0
            print('before: both positive on',x-r,x+r,'lower bound',min(low)*Q//1,'/',Q)
    with (ROOT/'results/bounds.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','numerator','denominator','negative_channel','positive_channel','margin_e14'])
        out.writerows(report)


if __name__=='__main__':
    main()
