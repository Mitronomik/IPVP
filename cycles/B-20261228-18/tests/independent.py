"""Recompute the evidence directly from ZIPs. No imports from the experiment or summaries."""
import numpy as np
import csv,io,itertools,json,zipfile,hashlib
from pathlib import Path
def load(path):
    with zipfile.ZipFile(path) as a:
        assert a.testzip() is None
        return json.loads(a.read('metadata.json')),{s[:-4]:np.load(io.BytesIO(a.read(s)),allow_pickle=False)
            for s in a.namelist() if s.endswith('.npy')}
def table(path):
    with open(path) as f:return list(csv.DictReader(f))
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-11)
def eq(a,b):assert np.array_equal(a,b)
def verify(meta,d,second,criteria,summary):
    g=meta['seed'];rng=np.random.default_rng(g+11+500000*second)
    m=meta['modes'];n=len(m)
    rank=np.array(list(itertools.permutations(range(4)))*2,dtype='u1')
    rng.shuffle(rank)
    eq(rank,d['rank'])
    risk=np.array([.002,.009,.035,.095])[rank]
    past=rng.random((48,48,4))<1-(1-risk[:,None,:])**4
    eq(past,d['history'])
    rand=rng.random((48,4))
    c=1+(rand.argsort(1).argsort(1)>=2).astype(int)
    prices=np.ones((6,48,4),int);prices[3]=c;prices[4]=3-c
    eq(prices,d['prices'])
    draws=rng.random((48,96,4));eq(draws,d['draw'])
    event=np.broadcast_to(draws<risk[:,None,:],(6,48,96,4)).copy()
    event[-1,:,48:]=draws[:,48:]<np.array([.095,.035,.009,.002])[rank][:,None,:]
    eq(event,d['change'])
    centre=d['initial']
    for pop,obj,post in zip(d['candidates'],d['practice'],d['centres']):
        close(centre,pop[0])
        best=sorted(range(len(pop)),key=lambda i:obj[i].sum())[:9]
        centre=(centre+3*pop[best].mean(0))/4
        close(centre,post)
    close(centre,d['policy'])
    budget=np.array([24,12,48,24,24,24])[:,None]+np.zeros((6,48),int)
    eq(budget,d['limit'])
    money=np.broadcast_to(budget,(n,6,48)).copy()
    faults=np.zeros((n,6,48,4),bool)
    units=np.arange(4)
    age=np.zeros((6,48,4),int)
    since=np.zeros((6,48),int)
    count=np.broadcast_to(past.sum(1),(6,48,4)).copy()
    exposed=np.full((6,48,4),192)
    fee=.02*prices
    for tick in range(48):
        last=.25+fee-.15*past[:,tick]
        smooth=last if not tick else (last+smooth)/2
        minimum=smooth.copy() if not tick else np.minimum(minimum,smooth)
    def splitnet(p,x):
        return np.tanh(x@p[:9].reshape(3,3)+p[9:12])@p[12:15]+x@p[15:18]+p[18]
    def learned(p,x):
        return np.tanh(x@p[:45].reshape(9,5)+p[45:50])@p[50:55]+x@p[55:64]
    row=m.index('split' if second else 'learned')
    w=d['policy']
    for t in range(96):
        faults|=event[:, :,t]
        age+=1;since+=1
        left=money[row]
        freq=np.log(1+80*count/exposed)
        if second:
            when=splitnet(w[:19],np.stack([np.log1p(since.astype(float)),np.log(np.maximum(1,left)/(96-t)),prices.mean(2)-1],axis=2))
            value=splitnet(w[19:],np.stack([np.log1p(age.astype(float)),freq,np.log(prices)],axis=3))
            value[prices>left[:,:,None]]=-np.inf
            choice=np.where((when>0)&np.isfinite(value.max(2)),value.argmax(2),4)
        else:
            features=np.stack([6*(last-.22),6*(smooth-.22),6*(minimum-.22),np.log1p(age.astype(float))/4,
                       np.zeros_like(age),.18*prices,freq,np.broadcast_to((3*np.minimum(1,left/(96-t)))[:,:,None],age.shape),
                       np.full_like(last,(96-t)/96)],axis=3)
            value=learned(w,features)
            value[prices>left[:,:,None]]=np.inf
            wait=learned(w,np.array([(.25-.22)*6]*3+[0.]*6))
            choice=np.where(value.min(2)<=wait,value.argmin(2),4)
        a=d['action'][:,:,:,t]
        eq(choice,a[row]);assert (a<=4).all()
        observe=a[:,:,:,None]==units
        cost=(observe*prices).sum(-1)
        money-=cost
        eq(cost,d['spent'][:,:,:,t]);assert money.min()>=0
        hit=faults&observe
        eq(hit.any(-1),d['corrected'][:,:,:,t])
        faults[observe]=False
        eq(faults.sum(-1),d['residual'][:,:,:,t])
        exposed+=observe[row]*age;count+=hit[row]
        last=np.where(observe[row],.25+fee-.15*hit[row],last)
        smooth=np.where(observe[row],(last+smooth)/2,smooth)
        minimum=np.minimum(minimum,smooth)
        age[observe[row]]=0;since[a[row]<4]=0
    eq(d['remaining'],money)
    eq(d['mistakes'],d['residual'].sum(-1))
    eq(d['action'][:,0,:,:48],d['action'][:,5,:,:48])
    if second:
        for alt in ('split_reversed','split_cold','split_pooled'):
            for z in [0,1,2,5]:eq(d['spent'][row,z],d['spent'][m.index(alt),z])
    errors=d['residual'].mean((2,3))/4
    for mi,name in enumerate(m):
        for ci,label in enumerate(meta['conditions']):
            rec=summary[g,name,label]
            close([float(rec[x]) for x in ('error','checks','spend')],
                  [errors[mi,ci],np.mean(np.sum(d['action'][mi,ci]<4,1)),np.mean(budget[ci]-money[mi,ci])])
    def hits(i):
        first=[];counts=np.zeros(4,int)
        for j,r in enumerate(rank):
            y=d['action'][i,0,j]
            ids=r[y[y!=4]]
            first.append(len(ids)>0 and ids[0]>=2)
            counts+=np.bincount(ids,minlength=4)
        return sum(first),counts
    for name,alt in [('frozen','frozen_reversed'),('learned','reversed')]+([('split','split_reversed')] if second else []):
        i=m.index(name);j=m.index(alt)
        first,freq=hits(i)
        slow,fast=freq[:2].sum(),freq[2:].sum()
        drop=0
        for cond in [3,4]:
            a=d['action'][i,cond]
            for z in range(4):
                drop+=((a==z).sum(1)*np.where(prices[cond,:,z]==1,1,-1)).sum()
        alone=(d['action'][i,1]<4).sum();enough=(d['action'][i,2]<4).sum()
        flags=[first>=32 and first-hits(j)[0]>=12,slow>0 and fast>=1.5*slow and enough>=2*alone,
               drop>=96,min(errors[m.index('periodic'),0],errors[j,0])-errors[i,0]>=.01]
        rec=criteria[g,name]
        eq([int(rec[k]) for k in ['choice','allocation','price','quality','passed']],[*map(int,flags),int(all(flags))])
        close([float(rec[k]) for k in ['first','fast','slow','drop']],[first/48,fast/48,slow/48,drop/192])
    print(g,'split' if second else 'base','OK',n*6*48*96,'decisions',flush=True)
for second in (False,True):
    for group in ('pilot','main'):
        root=Path('results')/('split' if second else '')/group
        checks={(int(r['seed']),r['mode']):r for r in table(root/'criteria.csv')}
        summary={(int(r['seed']),r['mode'],r['condition']):r for r in table(root/'systems.csv')}
        for r in table('audit/cohort.csv'):
            if r['group']!=group:continue
            g=int(r['seed']);orig=Path('artifacts')/f'run_{g}.zip'
            m,x=load(Path('artifacts')/f'split_{g}.zip' if second else orig)
            assert m['seed']==g and m['parent']==int(r['parent'])
            if second:assert m['base_sha256']==hashlib.sha256(orig.read_bytes()).hexdigest()
            verify(m,x,second,checks,summary)
        for r in table(root/'decision.csv'):
            selected=[v for (k,name),v in checks.items() if name==r['mode'] and v['origin']==r['origin']]
            assert len(selected)==int(r['n'])
            for k in ('choice','allocation','price','quality','passed'):assert sum(int(x[k]) for x in selected)==int(r[k])
