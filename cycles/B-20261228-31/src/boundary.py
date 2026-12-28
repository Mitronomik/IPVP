"""31A. Paired diagnostic actions when every habitual action is wrong."""
from pathlib import Path
import numpy as np
import sys
from cohort import parent,ROWS,ROOT,path,digest,read,save,same,gates
from run31 import simulate,play,A,B,C,D,E
from learner import fit,assign,evaluate_groups,update
from score29 import write,summarize


def archive(row): return ROOT/f"artifacts/boundary_{row['seed']}.zip"


def trial(seed,rep,mode,base,gate,arm):
    channel,world,select,_=base
    u,_,old,original,f,o,probe,judge,init,_=simulate(seed,rep,False,mode,channel,world)
    h=o['condition']
    # Fixed environment relative to the frozen habitual response, before either intervention.
    # This enforces the registered always-wrong condition even on rare parent errors.
    t=((old+2*h-1)%3).astype(np.int8)
    assert np.all(t!=old)
    diagnostic=(old[:B]+arm)%3
    x=u.copy()
    x[:,4:7]=np.eye(3)[(old+arm)%3]
    bit=play(diagnostic,t[:B],f[:B])
    net,curve=fit(init,x[:A],bit[:A])
    g=assign(net,x)
    before,after,loss=evaluate_groups(diagnostic,g[:B],bit,A)
    p=gates(gate,loss)
    b=p>=.5
    a=probe.integers(3,size=C-B,dtype=np.int8)
    y=play(a,t[B:C],f[B:C])
    def model(groups):
        table=update(groups[B:C],old[B:C],a,y)
        return table,table[groups,old].argmax(1).astype(np.int8)
    table,alt=model(g)
    _,pooled=model(np.zeros_like(g))
    # Do not expose a latent class in X even to the reference policy.
    oracle=model(h)[1][D:] if mode!='X' else np.full(E-D,-1,dtype=np.int8)
    side=judge.permutation(np.arange(D-C)%2).astype(np.int8)
    tested=np.where(side,alt[C:D],old[C:D])
    result=play(tested,t[C:D],f[C:D])
    compare=np.array([result[side==j].mean() for j in (0,1)])
    adopt=gates(select,compare)
    switch=b and adopt>=.5
    final=alt[D:] if switch else old[D:]
    return dict(**net,curve=curve,initial=bit,group=g,past=before,rates=after,loss=loss,
                model=table,truth=t,old=old,condition=h,flip=f.astype(np.int8),probe=a,bit=y,
                side=side,tested=tested,result=result,compare=compare,select=np.array(adopt),
                request=np.array(p),build=np.array(int(b)),switch=np.array(int(switch)),
                proposed=alt[D:],pooled=pooled[D:],oracle=oracle,executed=final,
                feedback=play(final,t[D:],f[D:]))


def run(i):
    row=ROWS[i]
    seed=row['seed']+20000000
    _,prior=read(path(row))
    gate={k[5:]:v for k,v in prior.items() if k.startswith('gate_')}
    base=parent(i)
    order=np.random.default_rng([seed,311]).permutation(24)
    cases=[trial(seed,int(j%8),'LPX'[j//8],base,gate,arm) for j in order for arm in (0,1)]
    arrays={k:np.stack([r[k] for r in cases]) for k in cases[0]}
    return dict(**row,exam=seed,main_sha256=digest(path(row)),modes='LPX',reps=8),dict(**arrays,order=order)


def score(row,detail):
    meta,d=read(archive(row))
    assert meta['main_sha256']==digest(path(row))
    r=dict(row)
    def rate(k): return (d[k]==d['truth'][:,D:]).mean(1)
    metrics=dict(build=d['build'],switch=d['switch'],actual=rate('executed'),proposed=rate('proposed'),
                 oracle=rate('oracle'),pooled=rate('pooled'),action_loss=d['loss'][:,0],class_loss=d['loss'][:,1],
                 gain=d['loss'][:,0]-d['loss'][:,1],initial=d['initial'].mean(1),
                 trial_old=d['compare'][:,0],trial_new=d['compare'][:,1])
    for i,j in enumerate(d['order']):
        for k in range(2):
            a=2*i+k
            m='LPX'[j//8]
            item={name:z[a] for name,z in metrics.items()}
            if m=='X': item['oracle']=''
            detail.append(dict(**row,mode=m,rep=j%8,arm=k,request=d['request'][a],select=d['select'][a],**item))
    for j,k in enumerate('LPX'):
        ids=d['order']//8==j
        for name,z in metrics.items():
            if k=='X' and name=='oracle': continue
            left,right=z[::2][ids],z[1::2][ids]
            r[k+'_habit_'+name]=left.mean()
            r[k+'_probe_'+name]=right.mean()
            r[k+'_delta_'+name]=(right-left).mean()
    return r


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='score':
        dest=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results'
        detail=[]
        summarize([score(row,detail) for row in ROWS],dest,'boundary_')
        write(dest/'boundary_episodes.csv',detail)
    else:
        i=int(sys.argv[2])
        file=archive(ROWS[i])
        meta,d=run(i)
        if mode=='fit': save(file,meta,d)
        else: assert mode=='verify'
        stored,arrays=read(file)
        assert meta==stored
        same(d,arrays)
        print(i,ROWS[i]['seed'],digest(file),'OK')
