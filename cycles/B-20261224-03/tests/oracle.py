"""Exact rational oracle from joint masses, independent of the model and its scorer."""
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
B=(0,1)
def bayes(groups):
    return sum(max((9*a+b)/10,(a+b)/2) for b,a in groups.values())
def exact(task,rule,view):
    groups=defaultdict(lambda:[F(),F()])
    k=task=='K'
    for m,a,y,E in product(B,B,B,B):
        hit=F(13,20) if k and m else F(1,2) if k else F(17,20)
        wy=(hit if a==y else 1-hit)/8
        for p in (B if rule=='forced' else [E] if rule=='copy' else [1-E] if rule=='oppose' else [2]):
            same=F(19,20) if k and m else F(1,2) if k else F(17,20)
            for z in ([-1] if p==2 else B):
                ref=p if m else E
                pr=1 if p==2 else same if z==ref else 1-same
                w=wy*pr/(2 if rule=='forced' else 1)
                bits=(a,y,E if not k else -1,p,z) if view=='full' else (y,z) if view=='lamps' else (y,E,z)
                groups[bits][m]+=w
    assert sum(sum(v) for v in groups.values())==1
    if view=='lamps' or (task=='D' and rule in ('copy','skip')):
        assert all(b==a for b,a in groups.values())
    return bayes(groups)
def conditional():
    total={}
    for c in (F(15,1000),F(55,1000),F(12,100)):
        r=F();probe=[]
        for hit in B:
            inside=F(13 if hit else 7,40);outside=F(1,4)
            yes=bayes({1:[outside/2,inside*F(19,20)],0:[outside/2,inside*F(1,20)]})-c*(inside+outside)
            no=bayes({0:[outside,inside]})
            r+=max(no,yes)
            probe.append(int(yes>no))
        total[float(c)]=float(r)
        print('K price',float(c),'test after miss/hit',probe,'utility',float(r))
    assert total=={.015:.575,.055:.541875,.12:.53}
def main():
    for task in ('K','D'):
        for rule in (['forced','skip'] if task=='K' else ['forced','skip','copy','oppose']):
            full=exact(task,rule,'full');blind=exact(task,rule,'lamps')
            print(task,rule,'success, full / lamps',float(full),float(blind))
            assert blind==F(1,2)
            assert full==F(str(dict(K=dict(forced=.59,skip=.53),D=dict(forced=.57,skip=.5,copy=.5,oppose=.64))[task][rule]))
    assert exact('D','forced','lamp_and_E')==F(57,100)
    conditional()
    assert exact('D','forced','full')-F(3,100)==F(54,100)
    assert exact('D','oppose','full')-F(3,100)==F(61,100)
    print('D utility, independent / oppose',.54,.61)
if __name__=='__main__':main()
