"""27A. Select and pay for information before the frozen cycle 27 controller acts."""
import sys
import hashlib
from pathlib import Path
import numpy as np
from cohort27 import ROWS, HERE, archive, digest
from world import draw, TRAIN, steps, success, output, pref, read, save, same
from learn27 import action_values, fit, NONE, WAIT, EDIT, BYPASS, SAFE, PRICE
from run27 import file, setup, evaluate, layout, extract
from score27 import measures, summarize

FEE=.02
# Left-only, left with both lines active, right with both active, right-only.
BANK=np.array([0,0,1,1,-1])
ISOLATE=np.array([True,False,False,True,False])
ARMS=('active','random','swap','auto','shuffled','common','hidden')

def path(row):
    return HERE/f"artifacts/paid_{row['seed']+50000}.zip"

def random_pair(rng,n):
    first=rng.integers(4,size=n,dtype='i1')
    second=rng.integers(3,size=n,dtype='i1')
    return first,second+(second>=first)

def measure(code,key,noise):
    # Return counts only for the chosen instrument. -1 denotes no measurement.
    k=noise.shape[2]
    out=np.full((len(code),k),-1,dtype='i1')
    i=np.where(code>=0)[0]
    bank=BANK[code[i]]
    open_line=(np.arange(k)!=key[i,bank,None])|~ISOLATE[code[i],None]
    readings=open_line[...,None]^(noise[i,bank]<1)
    out[i]=readings.sum(2)
    return out

def features(first,minimum,second):
    return np.c_[np.eye(4)[first],2.*minimum/7.-1,np.eye(4)[second]]

def follow(net,first,minimum):
    i=np.where(first>=0)[0]
    result=np.full(len(first),-1,dtype='i1')
    if not len(i):
        return result
    values=np.stack([output(net,features(first[i],minimum[i],np.full(len(i),k)))
                     for k in range(4)],1)
    values[np.arange(len(i)),first[i]]=-np.inf
    result[i]=np.where(values.max(1)>SAFE,values.argmax(1),-1)
    return result

def instrument_pair(net,start,key,noise,alert,lottery,arm):
    first=np.where(alert,start,-1).astype('i1')
    obs1=measure(first,key,noise)
    second=follow(net,first,obs1.min(1))
    if arm in ('auto','common','shuffled'):
        if arm=='shuffled':
            # Yoked count control, not an implementable policy.
            first=np.where(first>=0,lottery[0],-1)
            second=np.where(second>=0,lottery[1],-1)
        else:
            a,b=(0,3) if arm=='auto' else (1,2)
            first=np.where(alert,a,-1)
            second=np.where(alert,b,-1)
        obs1=measure(first,key,noise)
    obs2=measure(second,key,noise)
    return first,second,obs1,obs2

def program(selector,prior,m,random=None):
    first,second,left,right=m
    i=np.where((second>=0)&(BANK[first]!=BANK[second]))[0]
    k=left.shape[1]
    plan=np.full(len(first),-1,dtype='i1')
    display=np.zeros((len(first),2))
    if len(i):
        flip=BANK[first[i]]==1
        x=np.where(flip[:,None],right[i],left[i])
        y=np.where(flip[:,None],left[i],right[i])
        combos=2.*np.stack((np.repeat(x,k,1),np.tile(y,(1,k))),axis=2)/7.-1.
        v=output(selector,combos.reshape(-1,2)).reshape(len(i),-1)-PRICE
        chosen=v.argmax(1) if random is None else random[i]
        paid=v.max(1)>max(prior,SAFE)
        plan[i]=np.where(paid,chosen,-1)
        display[i]=combos[np.arange(len(i)),chosen]
    return plan,display

def downstream(frozen,m,key,internal,hit,amp,step,flip,arm='active',random=None):
    actor,selector,prior=frozen
    assert prior<SAFE
    plan,x=program(selector,prior,m,random)
    k=m[2].shape[1]
    paid=plan>=0
    free=paid&(plan//k==key[:,0])&(plan%k==key[:,1])
    if arm=='hidden':
        free[:]=False
    reversed_sign=hit&(internal|~free)
    failures=(~success(amp,step,reversed_sign[:,None]))^flip
    if arm=='swap':
        z=np.arange(len(plan)).reshape(-1,5)[:,[1,0,3,2,4]].ravel()
        failures=failures[z]
    action=np.full(len(plan),WAIT,dtype='i1')
    if paid.any():
        pred=action_values(actor,x[paid],2*failures[paid].mean(1)-1.)
        action[paid]=pred.argmax(1)+1
    answer=np.where(paid,np.packbits(failures,axis=1)[:,0],0).astype('u1')
    return plan,action,answer,free

def lesson(seed,n,a,b,frozen,net=None):
    rng=np.random.default_rng(seed)
    internal=rng.integers(2,size=n,dtype='i1').astype(bool)
    slot=rng.integers(5,size=n,dtype='i1')
    key=rng.integers(3,size=(n,2),dtype='i1')
    missing=rng.integers(4,size=n,dtype='i1')
    mask=missing<2
    key[np.arange(n)[mask],missing[mask]]=-1
    noise=rng.integers(10,size=(n,2,3,7),dtype='i1')
    first,second=random_pair(rng,n)
    obs1=measure(first,key,noise)
    if net is not None:
        second=follow(net,first,obs1.min(1))
    obs2=measure(second,key,noise)
    task=draw(rng,(n,9),TRAIN)
    cmd=steps(a,b,task['amp'],task['noise'],slot[:,None])
    flip=rng.integers(10,size=(n,9),dtype='i1')==0
    m=first,second,obs1,obs2
    plan,action,answer,free=downstream(frozen,m,key,internal,np.ones(n,bool),
                                       task['amp'][:,:5],cmd[:,:5],flip[:,:5])
    use=action!=WAIT
    reverse=np.where(action==EDIT,~internal,internal|~free)
    rewards=np.zeros((n,4),bool)
    rewards[use]=success(task['amp'][use,5:],cmd[use,5:],reverse[use,None])^flip[use,5:]
    return dict(first=first,second=second,obs1=obs1,obs2=obs2,plan=plan,
                action=action,answer=answer,outcome=np.packbits(rewards,axis=1)[:,0])

def returns(data):
    bits=np.unpackbits(data['outcome'][:,None],axis=1)[:,:4]
    pay=np.where(data['action']==WAIT,SAFE,bits.mean(1))
    return pay-PRICE*(data['plan']>=0)-FEE*(data['second']>=0)

def teach(seed,a,b,frozen):
    e=lesson(seed+101,32768,a,b,frozen)
    x=features(e['first'],e['obs1'].min(1),e['second'])
    net,loss=fit(seed+102,x,returns(e))
    q=lesson(seed+103,16384,a,b,frozen,net)
    y=returns(q)-FEE
    estimates=np.array([y[q['first']==j].mean() for j in range(4)])
    start=int(np.argmax(estimates)) if estimates.max()>SAFE else -1
    return net,start,dict(**pref('e',e),**pref('q',q),**pref('net',net),
                          estimates=estimates,loss=loss,start=np.array([start],dtype='i1'))

def examine_paid(seed,a,b,old,net,start,frozen):
    d=setup(seed+150,a,b,old)
    j=np.arange(len(d['candidate']))
    ix,mode=j//5,j%5
    key=layout(d)
    loc=d['candidate']
    alert=loc<5
    c=np.minimum(loc,4)
    lottery=random_pair(np.random.default_rng(seed+152),len(d['fault']))
    d['order']=np.stack(lottery,1)
    for arm in ARMS:
        m=instrument_pair(net,start,key,d['pulse_noise'][ix],alert,
                          (lottery[0][ix],lottery[1][ix]),arm)
        plan,act,ans,free=downstream(frozen,m,key,np.isin(mode,[0,2]),
            (loc==d['fault'][ix])&(mode!=4),d['probe_amp'][ix,c],d['probe_step'][ix,c],
            d['probe_draw'][ix,c]==0,arm,d['lottery'][ix] if arm=='random' else None)
        act[~alert]=NONE
        d.update(pref(arm,dict(plan=plan,action=act,answer=ans,free=free,
            first=m[0].astype('i1'),second=m[1].astype('i1'),obs1=m[2],obs2=m[3])))
    evaluate(d)
    return d

def run(row,op):
    seed=row['seed']+50000
    _,old=read(archive(row))
    _,prev=read(file(row))
    a,b=old['code'],old['decoder']
    frozen=extract(prev,'actor'),extract(prev,'selector'),prev['prior'][0]
    net,start,d=teach(seed,a,b,frozen)
    d.update(examine_paid(seed,a,b,old,net,start,frozen))
    h=hashlib.sha256()
    for _,v in sorted(net.items()):
        h.update(v.tobytes())
    info=dict(row,seed=seed,parent=row['seed'],parent_sha=digest(file(row)),weights=h.hexdigest(),schema=2)
    p=path(row)
    if op=='fit':
        save(p,info,d)
    persisted,data=read(p)
    assert persisted==info
    same(d,data)
    print(seed,op,'OK',info['weights'],digest(p),flush=True)

def score_paid(d):
    rows={a:measures(d,a) for a in ARMS}
    out={a+'_'+k:v for a,r in rows.items() for k,v in r.items()}
    active=rows['active']
    i=np.arange(0,len(d['candidate']),5)
    first=d['active_first']
    second=d['active_second']
    both=ISOLATE[first]&ISOLATE[second]&(BANK[first]!=BANK[second])
    eligible=ISOLATE[first[i+2]]&(BANK[first[i+2]]==d['missing'])
    out['isolated']=both[i].mean()
    out['eligible']=int(eligible.sum())
    out['stops']=int((second[i+2][eligible]<0).sum())
    out['early']=out['stops']/max(1,out['eligible'])
    out['start_code']=int(d['start'][0])
    for arm in ARMS:
        calls=(d[arm+'_first']>=0).astype(int)+(d[arm+'_second']>=0)
        out[arm+'_calls']=calls.mean()
        out[arm+'_calls_plus']=calls[i].mean()
        out[arm+'_calls_minus']=calls[i+2].mean()
        out['gain_'+arm]=active['paired']-rows[arm]['paired']
    assert np.array_equal(d['active_plan']>=0,d['random_plan']>=0)
    assert np.array_equal(d['active_plan'],d['swap_plan'])
    assert out['active_calls']==out['shuffled_calls']
    tests=dict(search=active['target']>=.8,repair=active['repair']>=.75,
        diagnosis=active['bypass']>=.75,safe=max(active[t+'_edit'] for t in ('W','Wm','N'))<=.05,
        defer=min(active[t+'_wait'] for t in ('Im','Wm'))>=.85,
        budget=max(active[t+'_test'] for t in ('Im','Wm'))<=.15,stable=active['N_alert']<=.15,
        random=out['gain_random']>=.4,swap=out['gain_swap']>=.4,
        isolate=out['isolated']>=.8,order=out['gain_shuffled']>=.4,early=out['early']>=.7)
    out.update({k+'_pass':int(v) for k,v in tests.items()})
    out['pass']=int(all(tests.values()))
    return out

def main(dest):
    rows=[]
    for row in ROWS:
        info,d=read(path(row))
        assert info['parent_sha']==digest(file(row))
        r=score_paid(d)
        rows.append(dict(row,seed=info['seed'],parent=row['seed'],**r))
        print(info['seed'],r['pass'],r['start_code'],*[f"{r[k]:.6f}" for k in ('isolated','early',
              'active_paired','active_W_edit','active_Im_wait','gain_shuffled','gain_auto')])
    summarize(rows,dest,'paid_')

if __name__=='__main__':
    if sys.argv[1]=='score':
        main(Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results')
    else:
        assert sys.argv[1] in ('fit','verify')
        run(ROWS[int(sys.argv[2])],sys.argv[1])
