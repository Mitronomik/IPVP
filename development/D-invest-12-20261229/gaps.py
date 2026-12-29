"""Descriptive maximum run of refusals per history, including right-censored runs."""
from model import *
table=[]
for row in rows('summary'):
    m=row['method'];w=row['world']
    a=read(w+'_'+m)['a']
    last=np.zeros(N,int);longest=np.zeros(N,int)
    for i in range(96):
        last=np.where(a[:,i],0,last+1)
        longest=np.maximum(longest,last)
    counts=np.bincount(longest,minlength=97)
    for length,n in enumerate(counts):
        table.append(dict(method=m,world=w,max_skips=length,n=n))
write('gaps',table)
