"""Observational equivalence after redefining the latent truth (post-result)."""
from fractions import Fraction as F
import csv
rows=[]
for k in (0,4,6,8,10):
    r=F(k,10)
    p=(16+4*r)/(17+8*r)
    flipped=F(1,4)+p/2
    # e1' = e1 XOR Z, eI' = eI XOR Z, conditional covariance
    cov=F(1,4)*F(3,4)*(1-2*F(1,5))*(1-2*F(3,10))
    assert cov==F(9,200)
    rows.append([k,str(p),str(flipped),str(p-flipped),str(cov)])
with open('results/counterexample.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['case','old_truth','alternate_truth','probability_difference','alternate_error_covariance'])
    w.writerows(rows)
