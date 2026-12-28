"""Descriptive post-result analysis of saved paths, no new environments or weights."""
import numpy as np
import csv
def data(key):
    with np.load('raw/'+key+'.npz') as f:return dict(f)
d=data('exam')
target=d['order']==d['damaged']
mask=target&(np.arange(120)[:,None]//3>=d['start'])
out=[]
for s in (11,23,37):
    for k,j in [('B',1),('C',2)]:
        path=data(f'run_{s}_{k}')
        a=path['choice']
        good=(a==j)&mask
        wrong=(a==3-j)&mask
        eligible=good|wrong
        first=eligible.argmax(0)
        for label,block in [('all',np.ones(2048,bool)),('wrong_first',wrong[first,np.arange(2048)])]:
            never=(~good.any(0))&block
            out.append(dict(seed=s,world=k,subset=label,n=block.sum(),never_good=never.sum(),
                never_fraction=never.sum()/block.sum(),both=(wrong.any(0)&good.any(0))[block].mean(),
                never_despite_3_errors=(never&((wrong*path['mistake']).sum(0)>=3)).sum(),
                late_choice=(good[96:,block].sum(0)/8).mean()))
with open('results/coverage.csv','w') as f:
    c=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
    c.writeheader();c.writerows(out)
# Count exposure to the good method in local training episodes.
balance=[]
for p in range(21):
    z=data(f'train_{p:02}')
    dmask=(np.arange(96)[None,:,None]//3>=z['start'][:,None,:])&(z['order']==z['damaged'][:,None,:])
    for j in (1,2):
        hit=(z['kind']==0)&(z['good']==j)
        m=dmask&hit[:,None,:]&((z['code']//2)%3==j)
        balance.append(dict(part=p,method=j,episodes=hit.sum(),seen=m.sum(),mistakes=(z['code'][m]%2).sum()))
with open('results/training_balance.csv','w') as f:
    c=csv.DictWriter(f,fieldnames=balance[0],lineterminator='\n')
    c.writeheader();c.writerows(balance)
