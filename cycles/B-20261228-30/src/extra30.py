"""Exploratory 30A. Same constructor and frozen second gate, paired controller interventions."""
import sys
import numpy as np
from scipy.special import expit
from pathlib import Path
from lineage import ROWS,ROOT,source,path,digest,read,save,same,KEYS,Adam
from agent import BUILD,SWITCH,construct,gates,old_q,new_q,evidence
from run30 import MODES,REPS,scene,perform,trial
from score29 import write,summarize


def archive(row):
    return ROOT/f"artifacts/profile_{row['seed']}.zip"


def profile(a,y):
    # No success labels for unchosen actions. Use the overall rate if missing.
    rates=[]
    for j in range(3):
        count=(a==j).sum(1)
        rates.append(np.divide((y*(a==j)).sum(1),count,out=y.mean(1),where=count>0))
    return np.std(rates,axis=0)


def train_gate(rng,obs,adv):
    # Expected improvement over the default. No action targets or regime labels.
    m=dict(mean=obs.mean(0),sd=obs.std(0)+.025,w=rng.normal(0,.35,(2,8)),
           b=np.zeros(8),v=rng.normal(0,.25,8),c=np.zeros(1))
    if obs.shape[1]==3: m["w"]=np.vstack([m["w"],np.zeros(8)])
    opt=Adam()
    x=(obs-m['mean'])/m['sd']
    history=[]
    for step in range(300):
        h=np.tanh(x@m['w']+m['b'])
        logit=h@m['v']+m['c'][0]
        p=expit(logit)
        # Entropy bonus .006. L2 on weights.
        delta=p*(1-p)*(.006*logit-adv)/len(p)
        dz=delta[:,None]*m['v']*(1-h*h)
        grad=dict(w=x.T@dz+.0001*m['w'],b=dz.sum(0),v=h.T@delta+.0001*m['v'],c=np.array([delta.sum()]))
        opt.step(m,grad,.035)
        history.append([np.mean(p*adv),p.mean()])
    return m,np.array(history)


def simulate(seed,mode,rep,parent,arm,alt):
    # alt=True only on practice R,T reps 10..29. Other practice arrays are reused unchanged.
    slot=MODES.index('R' if mode=='T' and not alt else mode)
    rng=np.random.default_rng([seed,30,int(alt),slot,rep])
    def get(n,after=False):
        x,t,f=scene(rng,n,mode,alt,arm,after)
        if alt and not (mode=='T' and after):
            # Undo the practice cycle, transpose rest and one movement.
            t=(t-1)%3
            t=np.array([1,0,2] if rep<20 else [0,2,1])[t]
        return x,t,f
    x,t,f=get(256)
    q=old_q(parent,x)
    a=q.argmax(1)
    y=perform(a,t,f)
    out=dict(initial_action=a.astype(np.int8),initial_bit=y,notice=evidence(q,a,y))
    x,t,f=get(1536)
    a=rng.integers(3,size=len(x))
    y=perform(a,t,f)
    model=construct(x,a,y)
    side,ta,ty,compare=trial(rng,get(512,True),parent,model)
    out.update(**model,fit_action=a.astype(np.int8),fit_bit=y,side=side.astype(np.int8),
               trial_action=ta.astype(np.int8),trial_bit=ty,compare=compare)
    if alt:
        side,ta,ty,pay=trial(rng,get(1024,True),parent,model)
        out.update(pay_side=side.astype(np.int8),pay_action=ta.astype(np.int8),pay_bit=ty,payout=pay)
    else:
        x,t,f=get(1024,True)
        out.update(old=old_q(parent,x).argmax(1).astype(np.int8),new=new_q(model,x).argmax(1).astype(np.int8),
                   target=t.astype(np.int8),flip=f.astype(np.int8))
    return out


def stacking(rows):
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def experiment(row):
    meta,data=read(path(row))
    _,old=read(source(row))
    parent={k:old['trace_'+k][-1] for k in KEYS}
    seed=row['seed']
    def sub(prefix): return {k[len(prefix)+1:]:v for k,v in data.items() if k.startswith(prefix+'_')}
    original=sub('practice')
    select=sub('select')
    replace=np.flatnonzero(np.isin(original['mode'],[2,4])&(original['rep']>=10))
    assert len(replace)==40
    changed=stacking([simulate(seed,MODES[original['mode'][i]],int(original['rep'][i]),parent,meta['arm'],True)
                      for i in replace])
    varied={k:v.copy() for k,v in original.items()}
    for k,v in changed.items(): varied[k][replace]=v
    fresh=seed+10000000
    order=np.random.default_rng([fresh,31,REPS]).permutation(REPS*5)
    test=stacking([simulate(fresh,MODES[i//REPS],int(i%REPS),parent,meta['arm'],False) for i in order])
    result=dict(order=order,replace=replace)
    for name,d in [('fresh',test),('changed',changed)]:
        result.update({name+'_'+k:v for k,v in d.items()})
    result['second']=gates(select,test['compare'])
    for experience,train in enumerate([original,varied]):
        advantage=gates(select,train['compare'])*(train['payout'][:,1]-train['payout'][:,0]-SWITCH)-BUILD
        for extend in range(2):
            def obs(d):
                if not extend: return d['notice']
                return np.column_stack([d['notice'],profile(d['initial_action'],d['initial_bit'])])
            rng=np.random.default_rng([seed,32])
            rng.normal(0,.35,(2,8))
            rng.normal(0,.25,8)
            m,h=train_gate(rng,obs(train),advantage)
            if not (experience or extend):
                same(m,sub('request'))
                assert h.tobytes()==data['build_history'].tobytes()
            key=f'v{experience}{extend}_'
            result.update({key+k:v for k,v in m.items()})
            result[key+'history']=h
            result[key+'request']=gates(m,obs(test))
    return dict(**row,exam=fresh,main_sha256=digest(path(row)),modes=MODES),result


def score(row,details):
    meta,d=read(archive(row))
    assert meta['main_sha256']==digest(path(row))
    s=dict(row)
    for code in ('00','01','10','11'):
        name='v'+code+'_'
        b=d[name+'request']>=.5
        use=b&(d['second']>=.5)
        a=np.where(use[:,None],d['fresh_new'],d['fresh_old'])
        acc=(a==d['fresh_target']).mean(1)
        net=.1+.8*acc-BUILD*b-SWITCH*use
        s[name+'utility']=net.mean()
        for j,k in enumerate(MODES):
            i=(d['order']//REPS)==j
            for metric,v in [('build',b),('switch',use),('accuracy',acc),('utility',net)]:
                s[name+k+'_'+metric]=v[i].mean()
        s[name+'balanced']=(s[name+'R_build']+1-s[name+'X_build'])/2
        for i,v in enumerate(d['order']):
            details.append(dict(**row,variant=name[:-1],mode=MODES[v//REPS],rep=v%REPS,
                                request=d[name+'request'][i],build=int(b[i]),select=d['second'][i],
                                switch=int(use[i]),accuracy=acc[i],net=net[i]))
    for k in ('balanced','utility','R_accuracy','X_build','R_build'):
        a,b,c,e=[s['v'+code+'_'+k] for code in ('00','01','10','11')]
        s[k+'_profile']=b-a
        s[k+'_experience']=c-a
        s[k+'_joint']=e-a
        s[k+'_interaction']=e-b-c+a
    return s


if __name__=='__main__':
    if sys.argv[1]=='score':
        out=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results'
        details=[]
        summarize([score(row,details) for row in ROWS],out,'extra_')
        write(out/'extra_episodes.csv',details)
    else:
        row=ROWS[int(sys.argv[2])]
        meta,d=experiment(row)
        if sys.argv[1]=='fit': save(archive(row),meta,d)
        else: assert sys.argv[1]=='verify'
        saved,arrays=read(archive(row))
        assert meta==saved
        same(d,arrays)
        print(sys.argv[2],row['seed'],digest(archive(row)),'OK')
