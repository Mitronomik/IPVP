"""Score all lines, retaining paired contrasts and all failures."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run49 import ROOT,ag,COHORT,CONDITIONS,N,TAGS,restore,read
from reference49 import policy,integrate,true_gain,reference

OUT = ROOT/'results'
SIZES = [0,2,4,6,8,12,16,24,32,48,64,80,96,100]


def panel(row):
    return 'pilot' if row['group']=='pilot' else 'main'+row['origin']


def sampled(d,g,tag,i):
    ix = slice(i*N,(i+1)*N)
    trace = d[tag+'_trace'][ix]
    use = (trace==1).any(1)
    cost = (trace==2).sum(1)*ag.FEE
    def net(q):
        return np.mean(use*16*(g[0]+q*(g[1]-g[0]))-cost)
    return dict(observed=net(d['future'][ix]/16.),conditional=net(d['q'][ix]),
                probes=np.mean(cost/ag.FEE),use=use.mean(),
                mse=np.mean((d[tag+'_final'][ix]-d['q'][ix])**2))


def score(row,tables):
    seed = int(row['seed'])
    _,d = read(ROOT/f'artifacts/evidence_{seed}.zip')
    g = true_gain(seed)
    ident = dict(panel=panel(row),seed=seed)
    data = {}
    conditions = CONDITIONS+[(n//2,n) for n in SIZES if n not in (0,2,100)]
    for i,(k,n) in enumerate(conditions):
        for h in ag.HORIZONS if i<len(CONDITIONS) else [16]:
            bench = reference(g,k,n,h)
            for tag in TAGS:
                label = dict(**ident,k=k,n=n,h=h,agent=tag)
                pi = policy(restore(d,tag),d['gain'],tag=='full',k,n,h)
                r = integrate(pi,g,k,n,h)
                assert r['net']<=bench['optimal']+1e-12
                tables['exact'].append(dict(**label,**r,**bench))
                data[tag,k,n,h,None] = r
                if h!=16 or i>=len(CONDITIONS):
                    continue
                tables['sample'].append(dict(**label,**sampled(d,g,tag,i)))
                for q in [0.,.1,.5,.9,1.]:
                    z = integrate(pi,g,k,n,h,q)
                    tables['fixed_q'].append(dict(**label,q=q,**z,
                        regret=max(0.,h*(g[0]+q*(g[1]-g[0])))-z['net']))
                    data[tag,k,n,h,q] = z

    def get(i=0,tag='full',q=None,h=16):
        return data[tag,*CONDITIONS[i],h,q]

    u = get()
    # Independent substitute with the same prior leaves the stopping law unchanged.
    swapped = u['use']*16*g.mean()-u['probes']*ag.FEE
    b = reference(g,0,0,16)
    mix = {tag:np.mean([get(i,tag)['net'] for i in range(3)]) for tag in TAGS}
    zero,one = get(q=0.),get(q=1.)
    reduction = 1-u['after']/u['before']
    ratio = u['net']/b['optimal']
    flags = dict(first_choices=[get(i)['first'] for i in (0,1,2,4,5)]==[2,2,0,0,1],
        masked_equal=len({get(i,'share')['first'] for i in range(3)})==1,
        short=get(h=1)['first']!=2,negative=zero['probes']<=3 and zero['use']==0,
        positive=one['probes']<ag.LIMIT and one['use']==1,
        low=get(q=.1)['use']<=.10,high=get(q=.9)['use']>=.85,
        learning=reduction>=.35,budget=1<=u['probes']<=7,
        efficiency=u['net']>0 and ratio>=.85,swap=u['net']-swapped>=.002,
        paired=mix['full']>mix['share'])
    tables['gates'].append(dict(**ident,**{k:int(v) for k,v in flags.items()},
                                 passed=int(all(flags.values()))))
    tables['lines'].append(dict(**ident,g0=g[0],g1=g[1],train0=d['gain'][0],train1=d['gain'][1],
        **u,reduction=reduction,**b,ratio=ratio,vs_fixed=u['net']-b['fixed'],
        swapped=swapped,drop=u['net']-swapped,mix=mix['full'],masked=mix['share'],
        delta=mix['full']-mix['share'],zeros=zero['probes'],ones=one['probes'],
        low_use=get(q=.1)['use'],high_use=get(q=.9)['use'],loss_zero=-zero['net'],
        shift_loss=16*(g[0]+.9*(g[1]-g[0]))-get(2,q=.9)['net'],
        masked_unknown=get(0,'share')['net'],masked_long=get(2,'share')['net'],
        short_net=get(h=1)['net'],long_net=get(h=64)['net'],
        few=get(1)['net'],many=get(2)['net']))


def main():
    tables = {name:[] for name in ['exact','sample','fixed_q','gates','lines']}
    for row in COHORT:
        score(row,tables)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    ci = []
    for group,block in pd.DataFrame(tables['lines']).groupby('panel'):
        for name,x in block.drop(columns=['panel','seed']).items():
            m = x.mean()
            width = student.ppf(.975,len(x)-1)*x.sem()
            ci.append(dict(panel=group,metric=name,n=len(x),mean=m,lower=m-width,upper=m+width))
    pd.DataFrame(ci).to_csv(OUT/'intervals.csv',index=False)
    print(pd.DataFrame(tables['gates']).drop(columns='seed').groupby('panel').sum().T)


if __name__=='__main__':
    main()
