"""Exploratory analysis of distinct reachable reward prefixes, counted once each."""
from trials import *
check()
t=read('tree')
w=t['reward']
out=[];examples=[];aggregate=[]
for m,s in itertools.product(MODES,SEEDS):
    op=t[m+str(s)].argmax(2)
    first=op[0,0]
    for j in [0,1]:
        for r in [0,1]:
            total=changes=0
            for i in range(11):
                ix=np.arange(0,len(w),2**(10-i))
                sel=ix[(op[ix,i]==j)&(w[ix,i]==r)]
                n=len(sel);flip=(op[sel,i+1]!=j).sum()
                total+=n;changes+=flip
                out.append(dict(mode=m,seed=s,first=first,previous_op=j,success=r,
                                step=i+1,prefixes=n,changes=flip))
            aggregate.append(dict(mode=m,seed=s,first=first,previous_op=j,success=r,
                                  prefixes=total,changes=changes,back_to_initial=int(j!=first)))
    assert sum(v['prefixes'] for v in aggregate[-4:])==4094
    for ix in [0,1023,2047]:
        examples.append(dict(mode=m,seed=s,outcomes=''.join('+' if x else '-' for x in w[ix]),
                             actions=''.join('I' if x else 'F' for x in op[ix])))
print('Identical greedy decisions 11 and 41',np.array_equal(t['Prior5011'].argmax(2),t['Prior5041'].argmax(2)))
write('prefixes',out);write('asymmetry',aggregate);write('examples',examples)
# Check equality of the two comparison policies on native tests
for b in BLOCKS:
    z=read(f'base{b}')
    np.testing.assert_array_equal(z['switch'],z['hazard'])
print('Switch and hazard controls coincide on all test cases')
# Summaries based on all rows, with denominators kept.
paired=[];twice=[]
for m,a in list(itertools.product(MODES,ARMS))+[('Ref','switch')]:
    for d in ['HL','LH']:
        rr=[r for r in rows('forks') if r['mode']==m and r['arm']==a and r['change']==d]
        paired.append(dict(mode=m,arm=a,direction=d,**{u:sum(int(r[u]) for r in rr)
                 for u in ['total','risk','revised','false','any_false','only_changed','only_stable','both']}))
    for n in ('HLH','LHL'):
        rr=[float(r['triplet']) for r in rows('profiles') if r['mode']==m and r['arm']==a and r['case']==n]
        twice.append(dict(mode=m,arm=a,case=n,triplet=np.mean(rr)))
write('pairs_totals',paired);write('twice',twice)
