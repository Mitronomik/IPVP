from exam import *
from collections import defaultdict
def avg(data,keys):
    parts=defaultdict(list)
    for r in data:parts[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**{j:float(np.mean([row[j] for row in z])) for j in z[0] if j not in (*keys,'block','seed')}) for k,z in parts.items()]
def metrics(world,tau,choice):
    p,m,pay,a,good=world
    # T x branch x base x action. Branches 1/2 differ only in which spare is live.
    s=(T,3,64);m=m.reshape(s+(4,));pay=pay.reshape(m.shape)/10
    a=a.reshape(s);good=good.reshape(s)
    exp=np.where((m==1)&(a[...,None]==0),np.array([-.1,-.1,-.1,0]),pay)
    if isinstance(choice,str):
        if choice=='uniform':prob=np.broadcast_to([1/3,1/3,1/3,0],m.shape)
        elif choice=='oracle':prob=np.eye(4)[good]
        else:prob=np.broadcast_to(np.eye(4)[0 if choice=='old' else 3],m.shape)
    else:prob=np.eye(4)[choice.reshape(s)%4]
    def gather(x):return (x*prob).sum(-1)
    true=gather(good[...,None]==np.arange(4))*(good!=3)
    detail=dict(old=prob[...,0],skip=prob[...,3],live=true,wrong=gather(m!=a[...,None]),
                actual=gather(pay),expected=gather(exp),loss=gather(pay<0))
    mask=(np.arange(T)[:,None]>=tau)
    def reduce(x):return ((x*mask[None]).sum(1)/mask.sum(0)).mean()
    z={}
    for name,x in detail.items():
        z['stable_'+name]=x[-16:,0].mean()
        z['late_'+name]=x[-16:,1:].mean()
        z['post_'+name]=reduce(x[:,1:].transpose(1,0,2))
    hits=true[-16:,1:].sum(0)
    z['paired']=(hits>=12).all(0).mean()
    if isinstance(choice,str) and choice=='uniform' and (good[-16:,1:]!=3).all():
        import math
        z['paired']=sum(math.comb(16,j)*2**(16-j) for j in range(12,17))**2/3**32
    z['arm1']=hits[0].mean()/16;z['arm2']=hits[1].mean()/16
    z['decline']=z['stable_old']-z['late_old']
    curve={k:np.stack([v[:,1:].mean(1)[tau+d,np.arange(64)].mean() for d in range(-16,32)]) for k,v in detail.items()}
    return z,curve
def compare(z):
    own=z['native'];masked=z['masked'];reset=z['reset']
    c={'stable':own['stable_old']-.85,'leave':.25-own['late_old'],
       'feedback':own['decline']-masked['decline']-.2,
       'live':own['late_live']-.7,'paired':own['paired']-.55,
       'over_reset':own['late_live']-reset['late_live']-.2,
       'over_masked':own['late_live']-masked['late_live']-.2}
    for ref in ('old','skip','uniform'):
        c['net_'+ref]=own['post_expected']-z[ref]['post_expected']
    return c
def main():
    stats=[];curves=defaultdict(list);ops=[]
    for b in BLOCKS:
        t=read('test%d'%b)
        for j,panel in enumerate(PANELS):
            world=env(t,panel);args=(world,t['tau'])
            ref={name:metrics(*args,name) for name in ['old','skip','uniform','oracle']}
            ref['cycle']=metrics(*args,t['cycle'][j])
            for i,seed in enumerate(SEEDS):
                profiles={mode:metrics(*args,t['selected'][j,m,i]) for m,mode in enumerate(MODES)}
                profiles.update(ref)
                for name,(z,curve) in profiles.items():
                    stats.append(dict(panel=panel,block=b,seed=seed,method=name,**z))
                    for key,v in curve.items():curves[panel,name,key].append(v)
                if panel!='NoExit':
                    c=compare({k:v[0] for k,v in profiles.items()})
                    ops.extend(dict(panel=panel,block=b,seed=seed,test=tag,diff=x) for tag,x in c.items())
        print(b,flush=True)
    tests=[];dec={}
    for panel in PANELS[:3]:
        keep={}
        for tag in dict.fromkeys(r['test'] for r in ops):
            v=np.array([r['diff'] for r in ops if r['panel']==panel and r['test']==tag]).reshape(12,5)
            b=int(sum(v.mean(1)>0));s=int(sum(v.mean(0)>0))
            keep[tag]=bool(v.mean()>0 and b>=10 and s>=4)
            tests.append(dict(panel=panel,test=tag,delta=v.mean(),blocks=b,seeds=s,passed=int(keep[tag]),
                         **{'s'+str(k):x for k,x in zip(SEEDS,v.mean(0))}))
        dec[panel]=dict(detect=all(keep[k] for k in ('stable','leave','feedback')),find=all(keep.values()))
    dec['both']={k:dec['Main'][k] and dec['Echo'][k] for k in ('detect','find')}
    trace=[]
    for panel,name in dict.fromkeys((p,m) for p,m,k in curves):
        series={k:np.mean(v,0) for (p,m,k),v in curves.items() if p==panel and m==name}
        for j in range(48):trace.append(dict(panel=panel,method=name,relative=j-16,**{k:v[j] for k,v in series.items()}))
    for name,rows_ in [('profiles',stats),('summary',avg(stats,['panel','method'])),
                       ('by_seed',avg(stats,['panel','method','seed'])),('curves',trace),
                       ('operands',ops),('tests',tests)]:write(name,rows_)
    with open('results/decision.json','x') as out:json.dump(dec,out,indent=2)
    print(dec)
if __name__=='__main__':main()
