"""One recorded route per training case. Counterfactuals are separate test arms."""
import hashlib,sys
import numpy as np
from cohort import ROOT,P,POOL
from apparatus25 import N,CODES,random_training,random_test,start,initial,edit,predict,target
from learner import (GRID,EDIT,COST,learn,design,audit_x,choose_audit,projected,edit_x,
                     choose_edit,read,save,same)

def pref(name,d):
    return {name+'_'+k:v for k,v in d.items()}

def train_case(seed,n,m=None):
    d=random_training(seed,n)
    f=d['fault']
    amp=d['amp']/100.
    alarm=np.where(f==6,0.,amp)+d['alarm_noise'].mean(1)/100.
    code=2*np.unpackbits(d['bits'][:,None,:],axis=1).astype('i1')-1
    desc=design(code,d['cal']/100.)
    # Exact output differences of the additive apparatus on the controlled probes.
    offset=(f[:,None]==np.arange(5))*amp[:,None]
    report=.5*(code*offset[:,None,:]).sum(2)*(d['kind']!=1)[:,None]+d['err']/100.
    signal=projected(code,report)
    if m is None:
        rng=np.random.default_rng(seed+1)
        loc=rng.integers(5,size=n,dtype='i1')
        step=rng.choice(GRID[GRID!=0],size=n)
        x=edit_x(alarm,desc,signal[np.arange(n),loc],step)
    else:
        loc,step,_=choose_edit(m,alarm,desc,signal)
        x=audit_x(alarm,desc)
    # Eight orthogonal replay objects; rewards only for the one logged update.
    after=offset.copy()
    after+=(loc[:,None]==np.arange(5))*step[:,None]
    after[:,4]=after[:,4].clip(-.5,.5)
    future=.5*CODES[:,:5].astype(float)
    improve=4.*(((offset@future.T)**2).mean(1)-((after@future.T)**2).mean(1))
    gain=improve if m is None else improve-(loc!=5)*EDIT
    d.update(loc=loc,step=np.rint(step*100).astype('i1'),gain=gain)
    return d,x,gain

def fit(seed):
    a,x,y=train_case(seed+11,49152)
    fixer,loss=learn(seed+12,x,y,2200)
    b,x,y=train_case(seed+13,24576,fixer)
    auditor,trace=learn(seed+14,x,y,1500)
    log=dict(**pref('update',a),**pref('probe',b),**pref('fixer',fixer),
             **pref('auditor',auditor),update_loss=loss,probe_loss=trace)
    return fixer,auditor,log

def exam(seed,base,fixer,auditor):
    d=random_test(seed+30)
    f,key,orig,pre,world,meter,alarm=start(base,d)
    n=len(f)
    row=np.arange(n)
    ix=row//7
    kind=d['kind'][ix]
    specs=design(d['code'],d['cal']/100.)[ix]
    route,q=choose_audit(auditor,alarm,specs)
    hidden_alarm=d['alarm_noise'][ix].mean(1)/100.
    hidden,_=choose_audit(auditor,hidden_alarm,specs)
    d.update(base=base,pre=pre,fault=f,alarm=alarm,values=q)
    def bytype(k):
        return (kind==k).argmax(1).astype('i1')
    def report(which,echo=False):
        a=np.minimum(which,5)
        code=d['code'][ix,a]
        x=.5*code
        actual=predict(pre,x,key,meter)
        independent=target(orig,x,key,world)
        duplicate=np.isin(kind[row,a],[1,4,5])|echo
        ref=np.where(duplicate[:,None],actual,independent)
        res=(actual-ref).round(10)+d['err'][ix,a]/100.
        return code,res,specs[row,a]
    def apply(name,r,loc,step):
        state=edit(pre,key,loc,step)
        d[name+'_route']=r.astype('i1')
        d[name+'_loc']=loc.astype('i1')
        d[name+'_step']=step
        d[name+'_state']=state
    def trial(name,r,alert,echo=False,swap=False):
        code,res,desc=report(r,echo)
        if swap:
            donor=np.arange(n).reshape(-1,7)[:,[0,1,3,4,2,5,6]].ravel()
            assert np.array_equal(r[donor],r)
            res=res[donor]
        signal=projected(code,res)
        loc,step,_=choose_edit(fixer,alert,desc,signal)
        if name=='active':
            d['active_report']=np.where((r!=6)[:,None],res,0.)
        apply(name,r,np.where(r==6,5,loc),np.where(r==6,0.,step))
    trial('active',route,alarm)
    trial('random',d['uniform'][ix],alarm)
    trial('echo',bytype(1),alarm)
    trial('tied',bytype(2),alarm)
    trial('rotated',route,alarm,swap=True)
    trial('lost',route,alarm,echo=True)
    trial('hidden',hidden,hidden_alarm)
    skip=np.full(n,6,dtype='i1')
    apply('none',skip,np.full(n,5,dtype='i1'),np.zeros(n))
    # Naive processing-weight compensation on the coupled inputs.
    apply('shortcut',skip,np.full(n,3,dtype='i1'),-alarm)
    # Closed-form diagnostic using no cause labels and the same cost model.
    candidate=np.argmin(specs.sum(2),1)
    r=np.where(alarm**2>COST+EDIT,candidate,6)
    code,res,_=report(r)
    g=projected(code,res)
    loc=np.abs(g).argmax(1)
    step=GRID[np.abs(GRID[None,:]+g[row,loc,None]).argmin(1)]
    ok=(r!=6)&(g[row,loc]**2>EDIT)
    apply('rule',r,np.where(ok,loc,5),np.where(ok,step,0.))
    return d

def run(i,op):
    assert i in range(len(POOL)) and op in ['fit','verify']
    meta=POOL[i].copy()
    g=meta['seed']
    path=ROOT/f'artifacts/trial_{g}.zip'
    if op=='fit':
        assert not path.exists()
    parent=P/f"artifacts/run_{meta['parent']}.zip"
    old=read(parent)[1]['base_w'][0]
    base=initial(g+1,old)
    fixer,auditor,d=fit(g)
    h=hashlib.sha256(base.tobytes())
    for m in (fixer,auditor):
        for _,w in sorted(m.items()):
            h.update(w.tobytes())
    meta.update(weights=h.hexdigest(),parent_sha=hashlib.sha256(parent.read_bytes()).hexdigest(),schema=1)
    d.update(exam(g,base,fixer,auditor))
    if op=='fit':
        save(path,meta,d)
    saved,arrays=read(path)
    assert saved==meta
    same(d,arrays)
    print(i,g,op,'OK',meta['weights'],hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
