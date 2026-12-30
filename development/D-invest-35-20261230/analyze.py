"""Frozen decisions. Aggregate paired outcomes before checking blocks and starts."""
from test35 import *
from collections import defaultdict
def avg(data,keys):
    parts=defaultdict(list)
    for r in data:parts[tuple(r[k] for k in keys)].append(r)
    result=[]
    for group,items in parts.items():
        labels=[k for k in items[0] if k not in (*keys,'block','seed')]
        values=np.array([[r[k] for k in labels] for r in items]).mean(0)
        result.append(dict(zip(keys,group),**dict(zip(labels,values))))
    return result
def metrics(world,t,name,choice):
    p,m,y,a,live=world
    tau,before,dest,states=schedule(t,name)
    origin=PERM[:,before]
    end=PERM[:,dest]
    x=y/10
    ev=np.where((m==1)&(a[...,None]==0),np.array([-.1,-.1,-.1,0]),x)
    ref=isinstance(choice,str)
    if ref and choice=='uniform':
        direct=np.full(p.shape,1/3);prevport=direct;skip=np.zeros_like(p,float)
        actual=x[...,:3].mean(-1);expected=ev[...,:3].mean(-1)
        import math
        pair=np.full(6,(sum(math.comb(16,j)*2**(16-j) for j in range(12,17))/3**16)**2)
    else:
        if ref:
            act=live if choice=='oracle' else np.full_like(live,0 if choice=='fixed' else 3)
        else:act=choice%4
        direct=act==live;prevport=act==origin[None,:,None,None];skip=act==3
        actual=np.take_along_axis(x,act[...,None],-1)[...,0]
        expected=np.take_along_axis(ev,act[...,None],-1)[...,0]
        pair=(direct[-16:,:,1:].sum(0)>=12).all(1).mean(-1)
    post=(np.arange(T)[:,None]>=tau)
    def after(v):return ((v[:,:,1:]*post[:,None,None,:]).sum(0)/post.sum(0)).mean((1,2))
    hits=direct[-16:,:,1:].mean((0,3))
    z=dict(stable=direct[-16:,:,0].mean((0,2)),late_old=prevport[-16:,:,1:].mean((0,2,3)),
           late_live=hits.mean(-1),late_skip=skip[-16:,:,1:].mean((0,2,3)),paired=pair,
           target1=hits[:,0],target2=hits[:,1],expected=after(expected),actual=after(actual),
           stable_expected=((expected[:,:,0]*post[:,None,:]).sum(0)/post.sum(0)).mean(1))
    byperm=[{k:v[j] for k,v in z.items()} for j in range(6)]
    profile={k:v.mean() for k,v in z.items()}
    for f in range(3):
        for d in range(3):
            if f!=d:
                mask=(origin[:,None]==f)&(end[:,1:]==d)
                assert mask.sum()==2
                profile['route%d%d'%(f,d)]=hits[mask].mean()
    curve={key:v.mean((1,2))[tau[None,:]+np.arange(-12,28)[:,None],np.arange(N)].mean(1)
           for key,v in [('live',direct[:,:,1:]),('old',prevport[:,:,1:]),('skip',skip[:,:,1:]),('expected',expected[:,:,1:])]}
    return profile,byperm,curve
def exchange(z):
    # Compare physical actions in logical coordinates, including abstentions.
    decoded=np.empty_like(z)
    for j,perm in enumerate(PERM):
        decoded[:,j]=np.r_[np.argsort(perm),3][z[:,j]%4]
    same=(decoded==decoded[:,:1]).all(1)
    return dict(whole=same.all(0).mean(),fraction=same.mean(),last=same[-16:,1:].mean(),
                whole_tail=same[-16:,1:].all(0).mean())
def contrasts(z):
    own=z['D35'];prev=z['D34']
    c={'stable':own['stable']-.85,'leave':.25-own['late_old'],'live':own['late_live']-.7,
       'paired':own['paired']-.55,**{k:v-.6 for k,v in own.items() if k.startswith('route')}}
    for k in ('reset','masked'):c['over_'+k]=own['late_live']-z[k]['late_live']-.2
    for k in ('fixed','skip','uniform'):c['net_'+k]=own['expected']-z[k]['expected']
    for k in ('late_live','paired','expected'):c['gain_'+k]=own[k]-prev[k]
    return c
def response(prob,meta):
    r=[]
    for i,channel in enumerate(prob):
        for role,sel in [('initial',slice(0,1)),('replacement',slice(1,3))]:
            z=channel[sel] # predecessor x next forecast x loss x example x action
            stay=(z.argmax(-1)==i).mean((0,1,3))
            soft=z[...,i].mean((0,1,3))
            r.append(dict(**meta,port=i,role=role,stay_win=stay[0],stay_loss=stay[1],
                       leave_effect=stay[0]-stay[1],prob_win=soft[0],prob_loss=soft[1],prob_effect=soft[0]-soft[1]))
    return r
def decide(ops):
    tests=[];by=defaultdict(list);dec={}
    for x in ops:by[x['panel'],x['test']].append(x['diff'])
    for (panel,name),k in by.items():
        v=np.reshape(k,(12,5))
        b=int(sum(v.mean(1)>0));s=int(sum(v.mean(0)>0))
        tests.append(dict(panel=panel,test=name,delta=v.mean(),blocks=b,seeds=s,
              passed=int(v.mean()>0 and b>=10 and s>=4),**{'s%d'%i:x for i,x in zip(SEEDS,v.mean(0))}))
    for panel in PANELS+['Probe']:
        dec[panel]=all(r['passed']==1 for r in tests if r['panel']==panel and not r['test'].startswith('gain_'))
    dec['transfer']=all(dec[k] for k in ('Main','Echo','Twice','Probe'))
    dec['training_gain']=all(r['passed']==1 for r in tests if r['panel'] in ('Main','Echo') and r['test'].startswith('gain_'))
    return tests,dec
def main():
    profiles=[];maps=[];ops=[];curves=defaultdict(list);swap=[];reaction=[]
    for b in BLOCKS:
        t=read('tape%d'%b)
        prob=read('probe%d'%b)['prob']
        for k,mode in enumerate(MODES[:2]):
            for i,s in enumerate(SEEDS):
                lines=response(prob[k,i],dict(block=b,seed=s,method=mode))
                reaction.extend(lines)
                if k==0:
                    for ln in lines:
                        for tag,value in [('retain',ln['stay_win']-.7),('effect',ln['leave_effect']-.2)]:
                            ops.append(dict(panel='Probe',block=b,seed=s,test='%s_%d_%s'%(ln['role'],ln['port'],tag),diff=value))
        for name in PANELS:
            w=environment(t,name);d=read('%s%d'%(name,b))
            refs={k:metrics(w,t,name,k) for k in ['fixed','skip','uniform','oracle']}
            refs['cycle']=metrics(w,t,name,d['cycle'])
            for i,s in enumerate(SEEDS):
                meta=dict(panel=name,block=b,seed=s)
                result={mode:metrics(w,t,name,d['selected'][k,i]) for k,mode in enumerate(MODES)}
                result.update(refs)
                for k,mode in enumerate(MODES):
                    swap.append(dict(**meta,method=mode,**exchange(d['selected'][k,i])))
                for mode,(summary,pm,curve) in result.items():
                    profiles.append(dict(**meta,method=mode,**summary))
                    for j,line in enumerate(pm):maps.append(dict(**meta,method=mode,perm=''.join(map(str,PERM[j])),**line))
                    for tag,v in curve.items():curves[name,mode,tag].append(v)
                vals=contrasts({k:v[0] for k,v in result.items()})
                ops.extend(dict(**meta,test=k,diff=v) for k,v in vals.items())
        print(b,'OK',flush=True)
    time=[]
    for panel,mode in dict.fromkeys((p,m) for p,m,k in curves):
        line={k:np.mean(v,0) for (p,m,k),v in curves.items() if p==panel and mode==m}
        for j in range(40):time.append(dict(panel=panel,method=mode,relative=j-12,**{k:v[j] for k,v in line.items()}))
    tests,dec=decide(ops)
    for name,data in [('profiles',profiles),('summary',avg(profiles,['panel','method'])),
           ('by_seed',avg(profiles,['panel','method','seed'])),('permutations',maps),
           ('by_perm',avg(maps,['panel','method','perm'])),('exchange',swap),('exchange_summary',avg(swap,['panel','method'])),
           ('reaction',reaction),('probe_summary',avg(reaction,['method','role','port'])),
           ('probe_seed',avg(reaction,['method','seed','role','port'])),('curves',time),('operands',ops),('tests',tests)]:
        write(name,data)
    with open('results/decision.json','x') as out:json.dump(dec,out,indent=2)
    print(dec)
if __name__=='__main__':main()
