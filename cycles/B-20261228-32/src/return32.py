"""32A, return to discrete actions; frozen search decision, freshly estimated response."""
import sys
import numpy as np
from pathlib import Path
from family import path,ROOT,ROWS,load,read,save,same,digest,gates,simulate
from method import learn,response,classify,COST
from learner import update
from run31 import play
from run32 import A,B,C,D,E,N,record
from score29 import write,summarize

MODES='LPXS'


def archive(row): return ROOT/f"artifacts/discrete_{row['seed']}.zip"


def trial(seed,rep,mode,base,gate):
    arm,prior,class_gate,judge=base
    rng=np.random.default_rng([seed,rep,324])
    blocks=[]
    for key in rng.integers(10**8,2**31,size=2):
        x,_,a,_,flip,log,*_=simulate(int(key),rep,False,mode,arm,prior)
        blocks.append((x,a,flip,log))
    rotation=blocks[0][3]['rotation']
    blocks[1][0][:,-6:]=blocks[1][0][:,-6:]@blocks[1][3]['rotation'].T@rotation
    x=np.vstack([b[0] for b in blocks])
    old=np.concatenate([b[1] for b in blocks])
    f=np.concatenate([b[2] for b in blocks])
    h=np.concatenate([b[3]['condition'] for b in blocks])
    target=(old+2*h-1)%3 if mode!='S' else old.copy()
    fit_seed,group_seed=map(int,rng.integers(1,2**31,size=2))
    random=int(rng.integers(3))
    scout=rng.integers(3,size=B-A,dtype=np.int8)
    cal=rng.integers(3,size=D-C,dtype=np.int8)
    side=rng.permutation(np.arange(E-D)%2).astype(np.int8)
    initial=play(old[:A],target[:A],f[:A])
    first,g0=classify(group_seed,x[:A],old[:A],initial,x[C:])
    obs=np.array([initial.mean(),gates(class_gate,first['loss'])])
    req=gates(gate,obs)
    search=bool(req>=.5)
    y=play((old[A:B]+scout)%3,target[A:B],f[A:B])
    net=learn(fit_seed,x[A:B],np.eye(7)[scout],y)
    variation=response(net,x[A:B])[:,:3].var(0)
    choice=int(variation.argmax())
    bit=play(cal,target[C:D],f[C:D])
    log=dict(old=old,truth=target,flip=f.astype(np.int8),condition=h,side=side,cal=cal,bit=bit,
             initial=initial,scout=scout,scout_bit=y,variation=variation,request=np.array(req),
             search=np.array(int(search)),evidence=obs,design=np.array(choice),random=np.array(random))
    record(log,'scout',net)
    def branch(name,net,g):
        table=update(g[:D-C],old[C:D],cal,bit)
        candidate=table[g,old[C:]].argmax(1).astype(np.int8)
        used=np.where(side,candidate[D-C:E-C],old[D:E])
        trial_bit=play(used,target[D:E],f[D:E])
        stats=np.array([trial_bit[side==i].mean() for i in (0,1)])
        accept=gates(judge,stats)
        selected=bool(accept>=.5)
        new=candidate[E-C:]
        action=new if selected else old[E:]
        prob=table[g[E-C:],old[E:]]
        exact=.1+.8*np.eye(3)[target[E:]]
        if mode=='X': exact=.5-.4*np.eye(3)[old[E:]]
        err=np.mean((prob-exact)**2)
        record(log,name,dict(**net,groups=g,table=table,compare=stats,trial=trial_bit,accept=np.array(accept),
                             candidate=new,action=action,error=np.array(err)))
    branch('habit',first,g0)
    branch('pooled',{},np.zeros(N-C,dtype=np.int8))
    # The diagnostic input at inference is the proposed diagnostic command, never the hidden label.
    for name,k in [('designed',choice),('neighbor',1),('chance',random)]:
        cmd=(old+k)%3
        u=x.copy()
        u[:,4:7]=np.eye(3)[cmd]
        yd=play(cmd[B:C],target[B:C],f[B:C])
        method,g=classify(group_seed,u[B:C],cmd[B:C],yd,u[C:])
        log[name+'_bit']=yd
        branch(name,method,g)
    prefix='designed' if search else 'habit'
    log['executed']=log[prefix+'_action']
    log['feedback']=play(log['executed'],target[E:],f[E:])
    return log


def run(i):
    row=ROWS[i]
    _,saved=read(path(row))
    gate={k[5:]:v for k,v in saved.items() if k.startswith('gate_')}
    seed=row['seed']+30000000
    base=load(i)
    order=np.random.default_rng([seed,325]).permutation(24)
    rows=[trial(seed,int(j%6),MODES[j//6],base,gate) for j in order]
    data={name:np.stack([r[name] for r in rows]) for name in rows[0]}
    return dict(**row,exam=seed,main_sha256=digest(path(row)),modes=MODES,reps=6),dict(**data,order=order)


def score(row,detail):
    meta,d=read(archive(row))
    assert meta['main_sha256']==digest(path(row))
    target=d['truth'][:,E:]
    rate=lambda a:(target==a).mean(1)
    old=rate(d['old'][:,E:])
    b=d['search'].astype(bool)
    use=np.where(b,d['designed_accept'],d['habit_accept'])>=.5
    control=(d['evidence'][:,1]>=.5)&(d['habit_accept']>=.5)
    active=rate(d['executed'])
    metrics=dict(search=d['search'],other=(b&(d['design']!=0)).astype(int),adopt=use.astype(int),old=old,
                 actual=active,legacy=np.where(control,rate(d['habit_candidate']),old),
                 error=np.where(b,d['designed_error'],d['habit_error']),
                 net=.1+.8*active-COST*b,observed=d['feedback'].mean(1))
    for k in ('designed','habit','chance','neighbor','pooled'):
        metrics[k]=rate(d[k+'_action'])
        metrics[k+'_forced']=rate(d[k+'_candidate'])
        metrics[k+'_gain']=active-metrics[k]
        metrics[k+'_error']=d[k+'_error']
    r=dict(row)
    for j,k in enumerate(MODES):
        ids=d['order']//6==j
        assert ids.sum()==6
        r.update({k+'_'+key:v[ids].mean() for key,v in metrics.items()})
    for j,v in enumerate(d['order']):
        detail.append(dict(**row,mode=MODES[v//6],rep=v%6,request=d['request'][j],design=d['design'][j],
                           chance_id=d['random'][j],**{key:a[j] for key,a in metrics.items()}))
    return r


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='score':
        dest=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results'
        detail=[]
        summarize([score(row,detail) for row in ROWS],dest,'discrete_')
        write(dest/'discrete_episodes.csv',detail)
    else:
        i=int(sys.argv[2])
        file=archive(ROWS[i])
        if mode=='fit': assert not file.exists()
        meta,d=run(i)
        if mode=='fit': save(file,meta,d)
        else: assert mode=='verify'
        stored,arrays=read(file)
        assert meta==stored
        same(d,arrays)
        print(i,ROWS[i]['seed'],digest(file),'OK')
