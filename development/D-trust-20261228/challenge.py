"""Exploratory rule after the main results and a dependence-aware interval check."""
from model import read,WORLDS,SEEDS,np
from analyze import export,profile,align
rows=[]
for k in WORLDS:
    d=read('test_'+k)
    c=d['count']
    odds=6**(2.*d['start']-4)
    prob=(1+6*odds)/(7*(1+odds))
    side=c[0]>=4
    paid=[];probs=[]
    for t,count in enumerate(c):
        change=np.where(side,count<=2,count>=6)
        prob=np.where(change,np.where(d['audit'][t],37/49,12/49),prob)
        side=side^change
        paid.append(change)
        probs.append(prob)
    z=profile(d,np.array(paid),np.array(probs))
    for label,span in [('all',None),('first12',range(12)),('late',range(4,12))]:
        values={v:(x if span is None else align(x,d['u'],span)).mean() for v,x in z.items()}
        rows.append(dict(world=k,window=label,**values))
export('exploratory_rule',rows)
# A yoked row depends on the preceding stream and itself. Add both lag-one terms.
corr=[]
for s in SEEDS:
    both=[]
    for k in WORLDS:
        d=read('test_'+k)
        f=read(f'paths_{s}_{k}')
        delta=(f['yoked']-d['target'])**2-(f['native']-d['target'])**2
        fee=.04*(np.roll(f['buy'],1,1)*1.-f['buy'])
        total=(delta+fee).mean(0)
        if k in ('switch','placebo'):both.append(total)
        def record(label,v):
            x=v-v.mean()
            rad=1.96*np.sqrt((x@x+2*x@np.roll(x,1))/len(x)**2)
            corr.append(dict(seed=s,label=label,mean=v.mean(),low=v.mean()-rad,high=v.mean()+rad))
        record(k+'_all',total)
        record(k+'_12',align(delta,d['u'],range(12)).mean(0))
    record('paired_all',np.mean(both,0))
export('neighbor_intervals',corr)
