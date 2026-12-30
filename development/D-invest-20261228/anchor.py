"""Analytic benchmark only. No imports from the training module."""
import csv,hashlib
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
OLD=Path(__file__).resolve().parent.parent/'D-bias-20261228'
if not OLD.exists():OLD=OLD.parent/'bias'
SHA={'11':'7cc7a7bd1b67e6efad88bea74d908c1d7ba383427d67215f07b8ae89c87f5f15',
     '23':'9868b1e007ab38f06d4acbefc0f5919621eb8bf7ebd6d08cfd235047572df721',
     '37':'40f377a2bee01e776409b07a88ad22d216b666f8bc6135e5c2f8cdd3202e6c90'}
def check():
    for s,digest in SHA.items():
        assert hashlib.sha256((OLD/f'raw/mlp_{s}.npz').read_bytes()).hexdigest()==digest
    path=OLD/'results/counterexample.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='2b8f846b71bf624a53313df7d196a344453cb5047c76da0dac1d23e729ef2a15'
    return list(csv.DictReader(open(path)))
@lru_cache(None)
def optimum(h,w=0,f=0):
    a=F(27,100)
    good=9**w
    poor=5**(w+f)
    b=(F(1,10)*good+F(1,2)*poor)/(good+poor)
    if h==1:return a,b
    return a+min(optimum(h-1,w,f)),b+(1-b)*min(optimum(h-1,w+1,f))+b*min(optimum(h-1,w,f+1))
if __name__=='__main__':
    rows=check()
    print('h,A,B,excess_B,best_start')
    for h in range(1,11):
        a,b=optimum(h)
        if h<=8:assert a==F(rows[h-1]['known']) and b==F(rows[h-1]['unknown'])
        print(h,a,b,float(b-a),'B' if b<a else 'A',sep=',')
