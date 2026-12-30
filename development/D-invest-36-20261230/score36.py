"""Fixed behavior and transfer contrasts. Reads completed tapes exclusively."""
from common import *
from collections import defaultdict
import json
REFS=('skip','zero','zeroP','cycle','cycleP','direct')
def group(data,keys):
    parts=defaultdict(list)
    for r in data:parts[tuple(r[k] for k in keys)].append(r)
    result=[]
    for k,items in parts.items():
        labels=[s for s in items[0] if s not in (*keys,'block','seed')]
        values=np.array([[r[s] for s in labels] for r in items]).mean(0)
        result.append(dict(zip(keys,k),**dict(zip(labels,values))))
    return result

def profile(env,t,panel,act,env_uniform):
    p,m,y,a,live=env
    tau=prev.schedule(t,panel)[0]
    idx=np.s_[-16:,:,1:,:]
    prior=live[-1,:,:1,:]
    hits=act==live;buy=act<3
    x=hits[idx];q=buy[idx];end=live[idx]
    actual=np.take_along_axis(y,act[...,None],-1)[...,0]/10.
    msg=np.take_along_axis(m,act[...,None],-1)[...,0]
    ev=np.where((msg==1)&(a==0),-.1*buy,actual)
    uniform=np.where(buy,env_uniform,ev)
    post=(np.arange(T)[:,None]>=tau)
    def after(v):
        return ((v[:,:,1:]*post[:,None,None,:]).sum(0)/post.sum(0)).mean()
    z=dict(stable=hits[-16:,:,:1].mean(),live=x.mean(),buy=q.mean(),
           quality=x.sum()/max(q.sum(),1),no_paid=float(not q.any()),correct_count=x.sum(),paid_count=q.sum(),
           paired=(x.sum(0)>=12).all(1).mean(),expected=after(ev),actual=after(actual),
           same_times_uniform=after(uniform),cost=.1*after(buy),
           stable_expected=((ev[:,:,0]*post[:,None,:]).sum(0)/post.sum(0)).mean())
    for i in range(2):
        ix=p[idx]==i
        z['buyP%d'%i]=q[ix].mean()
        z['hitP%d'%i]=x[ix].sum()/max(q[ix].sum(),1)
        z['nP%d'%i]=ix.sum()
    for i in range(3):
        for j in range(3):
            if i!=j:z[f'route{i}{j}']=x[(prior==i)[None,...]&(end==j)].mean()
    curve={key:v.mean((1,2))[tau[None,:]+np.arange(-12,28)[:,None],np.arange(32)].mean(1)
           for key,v in [('live',hits[:,:,1:]),('buy',buy[:,:,1:]),('expected',ev[:,:,1:])]}
    return z,curve

def conditions(prof,ref):
    a=prof['all'];f=prof['free']
    required={'live':a['live']-.7,'stable':a['stable']-.85,'paired':a['paired']-.55,
              **{k:v-.6 for k,v in a.items() if k.startswith('route')}}
    free={'buy':f['buy']-.25,'quality':f['quality']-.60,'excess':f['live']-f['buy']/3-.10,
          'over_uniform':f['expected']-f['same_times_uniform'],
          **{'over_'+k:f['expected']-ref[k]['expected'] for k in REFS[:3]}}
    for label in ('reset','masked'):
        required[label]=a['live']-prof['all_'+label]['live']-.2
        free[label]=f['live']-prof['free_'+label]['live']-.1
    return required,free

def decision(ops):
    groups=defaultdict(dict)
    for r in ops:
        k=(r['panel'],r['arm'],r['part'],r['test'])
        slot=(r['block'],r['seed'])
        assert slot not in groups[k]
        groups[k][slot]=r['diff']
    tests=[];items=defaultdict(list)
    for (panel,arm,part,test),d in groups.items():
        assert len(d)==60
        v=np.array([[d[b,s] for s in SEEDS] for b in BLOCKS])
        assert np.isfinite(v).all()
        blocks=v.mean(1)>0;seeds=v.mean(0)>0
        ok=bool(v.mean()>0 and blocks.sum()>=10 and seeds.sum()>=4)
        tests.append(dict(panel=panel,arm=arm,part=part,test=test,mean=v.mean(),blocks=blocks.sum(),seeds=seeds.sum(),
                          passed=int(ok),**{f's{s}':v[:,i].mean() for i,s in enumerate(SEEDS)}))
        items[panel,arm,part].append((ok,blocks,seeds))
    combined=[]
    for panel in PANELS:
        for arm in ARMS:
            for label,parts in [('A',['A']),('B',['B']),('C',['C']),('all480',['all480']),('ABC',['A','B','C'])]+([('gain',['gain'])] if arm=='D36' else []):
                bits=sum([items[panel,arm,k] for k in parts],[])
                assert len(bits)==dict(A=11,B=9,C=9,all480=11,ABC=29,gain=3)[label]
                nb,ns=[int(np.logical_and.reduce([v[k] for v in bits]).sum()) for k in (1,2)]
                count=sum(z[0] for z in bits)
                combined.append(dict(panel=panel,arm=arm,part=label,met=count,total=len(bits),common_blocks=nb,
                                     common_seeds=ns,passed=int(count==len(bits) and nb>=10 and ns>=4)))
    return tests,combined

def score():
    raw=[];ops=[];alt=[];reactions=[];lines=defaultdict(list)
    for b in BLOCKS:
        t=read(f'tape{b}');pr=read(f'probe{b}')['prob']
        for k,group0 in enumerate(pr):
            for i,seed in enumerate(SEEDS):
                for port in range(3):
                    for role,ix in [('first',slice(0,1)),('replacement',slice(1,3))]:
                        for mode,count in [('all',3),('free',4)]:
                            prob=group0[i,port,ix,...,:count]
                            stay=(prob.argmax(-1)==port).mean((0,1,3))
                            soft=(prob[...,port]/prob.sum(-1)).mean((0,1,3))
                            reactions.append(dict(block=b,arm=ARMS[k//2],stage=STAGES[k%2],seed=seed,mode=mode,port=port,
                                 role=role,stay_win=stay[0],stay_loss=stay[1],effect=stay[0]-stay[1],
                                 pwin=soft[0],ploss=soft[1]))
        for panel in PANELS:
            meta=dict(panel=panel,block=b)
            env=prev.environment(t,panel)
            p,m,y,a,live=env
            env_uniform=np.where((m[...,:3]==1)&(a[...,None]==0),-.1,y[...,:3]/10.).mean(-1)
            rec=read(panel+str(b));ref={}
            for name,act in zip(REFS,rec['alt']):
                z,cur=profile(env,t,panel,act,env_uniform);ref[name]=z
                alt.append(dict(**meta,method=name,**z))
                for key,val in cur.items():lines[panel,'ref',0,name,key].append(val)
            for i,seed in enumerate(SEEDS):
                cases={}
                for j,arm in enumerate(ARMS):
                    for k,stage in enumerate(STAGES):
                        h={}
                        for l,mode in enumerate(MODES):
                            z,cur=profile(env,t,panel,rec['selected'][j,k,l,i]%4,env_uniform)
                            raw.append(dict(**meta,arm=arm,stage=stage,mode=mode,seed=seed,**z));h[mode]=z
                            for key,val in cur.items():lines[panel,arm,stage,mode,key].append(val)
                        cases[arm,stage]=h
                        for part,cond in zip((('A','B') if k==0 else ('all480','C')),conditions(h,ref)):
                            for label,diff in cond.items():
                                ops.append(dict(**meta,arm=arm,seed=seed,part=part,test=label,diff=diff))
                for stage,mode,q in [(360,'all','live'),(480,'free','live'),(480,'free','expected')]:
                    d=cases['D36',stage][mode][q]-cases['D35',stage][mode][q]
                    ops.append(dict(**meta,arm='D36',seed=seed,part='gain',test=mode+'_'+q,diff=d))
        print(b,'OK',flush=True)
    time=[]
    for panel,arm,stage,mode in dict.fromkeys(k[:-1] for k in lines):
        line={key:np.mean(lines[panel,arm,stage,mode,key],0) for key in ('live','buy','expected')}
        for j in range(40):
            time.append(dict(panel=panel,arm=arm,stage=stage,mode=mode,relative=j-12,**{k:v[j] for k,v in line.items()}))
    tests,verdict=decision(ops)
    cols=['panel','arm','stage','mode']
    for name,data in [('profiles',raw),('summary',group(raw,cols)),('by_seed',group(raw,cols+['seed'])),
            ('alternatives',alt),('reference',group(alt,['panel','method'])),('curves',time),
            ('reaction',reactions),('probes',group(reactions,['arm','stage','mode','port','role'])),
            ('operands',ops),('tests',tests),('decision',verdict)]:
        write(name,data)
    with open('results/decision.json','x') as out:json.dump(verdict,out,indent=2)
if __name__=='__main__':score()
