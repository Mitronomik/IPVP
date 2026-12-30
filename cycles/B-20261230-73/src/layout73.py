"""Decode the immutable choice archives in the order used by deploy_actions."""
from decide73 import HORIZONS,CASES as DECLARED

# one_horizon filters the case list. deploy_actions concatenates by horizon.
CASES = [case for h in HORIZONS for case in DECLARED if case[0]==h]
assert sorted(CASES)==sorted(DECLARED)
assert CASES[:28]==DECLARED[:28]

if __name__=='__main__':
    print('row,horizon,scene,policy,metadata_row,prob_row')
    j = 0
    for i,case in enumerate(CASES):
        h,s,p = case
        print(i,h,s,p,DECLARED.index(case),j if p=='agent' else '',sep=',')
        j += p=='agent'
