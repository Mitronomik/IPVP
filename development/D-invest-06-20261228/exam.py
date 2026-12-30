"""Generate paired potential records once, then evaluate the fixed policies."""
from model import *
import csv
OFFERS=np.array([[.04,.45,.0005],[.45,.04,.0005],[.45,.45,.0005],[.04,.04,.009]])
B=np.array([[.5,.5],[.2,.2],[.5,.2],[.2,.5]])
MASK=np.array([[0,0],[0,1],[1,0],[1,1]],dtype='u1')
FEE=np.array([.025,.23])
def contexts():
    anchors=[]
    for seed in OLD:
        with np.load(ROOT/f'raw/start{seed}.npz') as u:
            w=[u[f'final{i}'] for i in range(6)]
        for d in np.arange(6,28,3)/100:
            for i,(a,b,c) in enumerate(OFFERS):
                x=np.array([[-d/.2,np.log(a/.1),np.log(b/.1),c/.005],
                            [ d/.2,np.log(b/.1),np.log(a/.1),c/.005]])
                left,right=forward(x,w)[-1].argmax(1)
                anchors.append([seed,d,i+1,left,right,int(left>=3),int(right>=3)])
    return np.array(anchors)
def dual(g,b,n):
    # monotone coupling of binomials at b-.17 and b+.17
    base=g.multinomial(n,np.stack((b-.17,0*b+.34,.83-b),axis=-1))
    return np.stack((base[...,0]+base[...,1],base[...,0]),axis=-1)
def generate():
    anchors=contexts()
    with open('results/anchors.csv','x') as out:
        wr=csv.writer(out)
        wr.writerow(['old','magnitude','offer','action_neg','action_pos','q_neg','q_pos'])
        wr.writerows(anchors)
    g=gen(0,2)
    anchor,level,rep=np.indices((96,4,16)).reshape(3,-1)
    b=B[level]
    h=g.binomial(48,b)
    re=g.binomial(128,b)
    native=g.binomial(64,b)
    alt=dual(g,b,64)
    future=g.binomial(256,b)
    other=dual(g,b,256)
    save('blocks',anchors=anchors,anchor=anchor,level=level,rep=rep,b=b,h=h,re=re,
         native=native,alt=alt,future=future,other=other)
def expand():
    d=read('blocks')
    i,price,mask=np.indices((len(d['h']),2,4)).reshape(3,-1)
    m=MASK[mask]
    q=d['anchors'][d['anchor'][i],5:].astype('u1')
    alt=d['alt'][i[:,None],np.arange(2),m]
    other=d['other'][i[:,None],np.arange(2),m]
    return dict(i=i,price=price,mask=mask,m=m,q=q,c=FEE[price,None],alt=alt,other=other,
        level=d['level'][i],old=d['anchors'][d['anchor'][i],0].astype(int),
        **{key:d[key][i] for key in ('b','h','re','native','future')})
def simulate(d,s):
    q,h,c=d['q'],d['h'],d['c']
    first=params(s,1);end=params(s,0)
    def select(history):
        v=forward(first_x(q,history,c),first)[-1]
        return v.argmin(-1).astype('u1')
    r=select(h)
    def finish(route,history):
        same=q[...,None]==np.arange(2)
        y=np.where(route[...,None]==2,np.where(same,d['native'][...,None],d['alt'][...,None]),
                   np.where((route[...,None]==1)&same,d['re'][...,None],0))
        v=forward(end_x(q,history,route,y),end)[-1]
        return v.argmin(-1).astype('u1')
    z=np.zeros_like(q);one=z+1
    swapped=select(h[:,::-1])
    cheap=(c<.1)&(h/48>=.38)
    rule=q^((d['native']-d['alt']>.01*64)&cheap).astype('u1')
    choices={'own':(r,finish(r,h)),'reversed_history':(swapped,finish(swapped,h[:,::-1])),
        'skip':(z,finish(z,h)),'repeat':(one,finish(one,h)),'balance':(2*one,finish(2*one,h)),
        'keep':(z,q),'never':(z,z),'always':(z,one),'oracle':(z,q^d['m']),
        'simple':(2*cheap.astype('u1'),rule)}
    # All four possible sources of audit answers for conditional permutation.
    # Actions on the same pair/price are matched by original archive.
    assert (np.diff(r.reshape(-1,4,2).astype(int),axis=1)==0).all()
    for k in range(4):
        choices[f'mixture{k}']=(r,choices['own'][1][d['i']*8+d['price']*4+k])
    save('decisions'+str(s),**{key:np.stack(val,-1) for key,val in choices.items()})
def metrics(d,a):
    r,y=a[...,0],a[...,1]
    q,m,b=d['q'],d['m'],d['b']
    edit=y!=q
    correct=edit==m
    paid=(r!=0)*d['c']
    risk=b+np.where(m,-.17,.17)*edit
    real=np.where(edit,d['other'],d['future'])/256
    return dict(balance=(r==2).mean(1),repeat=(r==1).mean(1),audit=(r!=0).mean(1),
        targeted=((r==2)==(b==.50)).all(1)&((r!=1).all(1)),
        change=edit.mean(1),pair_correct=correct.all(1),side_correct=correct.mean(1),
        asymmetry=y[:,0]!=y[:,1],risk=risk.mean(1),fee=paid.mean(1),
        cost=(risk+paid+.01*edit).mean(1),observed=(real+paid+.01*edit).mean(1))
def summarize(d,s):
    choices=read('decisions'+str(s))
    v={k:metrics(d,a) for k,a in choices.items()}
    v['sham']={j:np.mean([v['mixture'+str(k)][j] for k in range(4)],0)
               for j in v['own']}
    for k in range(4):del v['mixture'+str(k)]
    asym=d['q'][:,0]!=d['q'][:,1]
    cheap=d['price']==0
    hi=d['level']==0
    low=d['level']==1
    core=asym&cheap&hi
    selectors={'main':core,'sameQ':(~asym)&cheap&hi,'expensive':hi&(~cheap),'low':low&cheap,
               'mixed':(~low)&(~hi)&cheap,'mixed_expensive':(~low)&(~hi)&(~cheap),'low_expensive':low&(~cheap)}
    rows=[]
    for group,mask in selectors.items():
        for old in (0,*OLD):
            sub=mask if old==0 else mask&(d['old']==old)
            for world in [-1,0,1,2,3]:
                a=sub if world<0 else sub&(d['mask']==world)
                if not a.any():continue
                for name,stats in v.items():
                    rows.append(dict(new=s,old=old,group=group,world='all' if world<0 else format(world,'02b'),
                         policy=name,n=a.sum(),**{k:x[a].mean() for k,x in stats.items()}))
    def mean(k,m=core,name='own'):return float(v[name][k][m].mean()) if m.any() else None
    tests={}
    def test(name,x,op,z):
        tests[name]=dict(observed=x,op=op,reference=z,ok=bool(x is not None and z is not None and
            {'>=':lambda:x>=z,'<':lambda:x<z,'<=':lambda:x<=z}[op]()))
    for old in OLD:
        test(f'coverage{old}',int((core&(d['old']==old)).sum()//64),'>=',1)
    test('balance',mean('balance'),'>=',.85)
    for k,th in [(0,.85),(1,.8),(2,.8)]:test('pair'+format(k,'02b'),mean('pair_correct',core&(d['mask']==k)),'>=',th)
    test('drop',mean('pair_correct')-mean('pair_correct',core,'sham') if core.any() else None,'>=',.4)
    for pol in ['keep','repeat']:test('cost_vs_'+pol,mean('cost'),'<',mean('cost',core,pol))
    test('expensive',mean('audit',selectors['expensive']),'<=',.05)
    test('low',mean('audit',selectors['low']),'<=',.15)
    test('low00',mean('pair_correct',selectors['low']&(d['mask']==0)),'>=',.90)
    test('target',mean('targeted',selectors['mixed']),'>=',.75)
    return rows,dict(tests=tests,ok=all(t['ok'] for t in tests.values()))
if __name__=='__main__':
    validate()
    generate()
    d=expand()
    rows=[];tests={}
    for s in SEEDS:
        simulate(d,s)
        a,b=summarize(d,s)
        rows+=a;tests[s]=b
        print(s,'failed',[name for name,t in b['tests'].items() if not t['ok']])
    with open('results/summary.csv','x') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    with open('results/decision.json','x') as f:
        json.dump(dict(results=tests,all_pass=all(v['ok'] for v in tests.values())),f,indent=2,allow_nan=False)
    print(len(d['m']),'pair rows per controller',len(rows),'summary rows')
