"""Fresh coupled worlds and ablations. Pre-decision inputs are matched across I and W."""
import sys,hashlib
import numpy as np
from parents import ROWS,ROOT,path,sources,digest
from stream import (controllers,legacy,settings,environment,train,snapshot,suppression,unit,
                    witness,features,proposals,policy,action_values,EDIT,BYPASS,WAIT,SAFE,FEE)
from run27 import setup
from world import save,read,same,success,pref,GRID
ARMS=('active','legacy','before','initial','shuffle','random','cross','force','blind','false',
      'oracle','rule','swap')
N=256

def panel28(seed,c):
    old=c[0]
    d=setup(seed+150,old['code'],old['decoder'],old)
    assert len(d['fault'])==N
    # Keep one shared alert and one normal control from the real 26R panel.
    idx=np.arange(N)*5
    assert np.array_equal(d['candidate'][idx],d['candidate'][idx+1])
    d['loc']=d['candidate'][idx]
    plan,x,base=legacy(c,d['key'],d['pulse_noise'],d['loc']<5)
    normal,nx,nbase=legacy(c,d['key'],d['pulse_noise'],d['candidate'][idx+4]<5)
    d.update(plan=plan,x=x,base=base,normal_plan=normal,normal_x=nx,normal_base=nbase)
    rng=np.random.default_rng(seed+160)
    d.update(polarity=rng.integers(2,size=N,dtype='i1').astype(bool),coin=rng.random((N,7)),
        wflip=rng.random((N,2,7))<.1,path_coin=rng.random((N,37)),random_wave=unit(rng.normal(size=(N,8))))
    return d

def run_arm(d,c,config,snap,arm,rating=proposals):
    net,w=snap['final']
    if arm in ('before','shuffle'):
        net,w=snap[arm]
    if arm=='initial':
        w=snap['initial'][1]
    ids=config['order']
    k=np.arange(N)
    fault=d['fault']
    loc=d['loc']
    valid=d['plan']>=0
    hit=loc==fault
    slot=np.minimum(loc,4)
    for role in range(4):
        signal=np.tile(w[ids[role]],(N,1))
        if arm=='random':
            signal=d['random_wave']
        if arm=='cross' and role in (1,2):
            signal=np.tile(w[ids[3-role]],(N,1))
        if arm=='oracle' and role in (1,2):
            signal=np.tile(config['profile'][role-1],(N,1))
        r=np.full(N,role)
        p=np.stack([suppression(r,s,config['profile']) for s in (np.zeros_like(signal),signal)],1)*d['base'][:,None]
        raw=np.stack([witness(p[:,j],d['polarity'],d['coin'],d['wflip']) for j in (0,1)],1)
        if arm=='blind':
            # Swap the same four positions inside each block of seven.
            cols=np.arange(raw.shape[-1])%7%2==0
            raw[:,:,:,cols]=raw[:,:,::-1,cols].copy()
        if arm=='false':
            raw[:,:,1]=d['polarity'][:,None,None]^d['wflip'][:,None,1]
        x=features(raw)
        value=rating(net,x)
        method=policy(value,valid)
        if arm=='legacy':
            method=valid.astype('i1')
        if arm=='force':
            method=valid.astype('i1')*2
        if arm=='rule':
            delta=abs(raw.sum(-1)[:,:,0]-raw.sum(-1)[:,:,1])
            method=np.where(valid,np.where(7*delta[:,0]<=2*raw.shape[-1],1,np.where(7*delta[:,1]<=2*raw.shape[-1],2,0)),0).astype('i1')
        chosen=p[k,np.maximum(method-1,0)]
        blocked=d['path_coin']<chosen[:,None]
        queried=method!=0
        amp=d['probe_amp'][k,slot]
        cmd=d['probe_step'][k,slot]
        flip=d['probe_draw'][k,slot]==0
        # I reverses the internal proposal. W reverses only when the path transmits.
        answers=np.stack([(~success(amp,cmd,rev))^flip for rev in
            (hit[:,None],hit[:,None]&~blocked[:,:5])],axis=1)
        if arm=='swap':
            answers=answers[:,::-1]
        answers[~queried]=False
        actions=np.tile(np.where(loc<5,WAIT,0).astype('i1')[:,None],(1,2))
        if queried.any():
            for j in range(2):
                v=action_values(c[1],d['x'][queried],features(answers[queried,j]))
                actions[queried,j]=1+v.argmax(1)
        # Exact projection of the sign intervention, independently verified via
        # matrix multiplication for the active arm, below.
        on_target=(actions==EDIT)&hit[:,None]
        rev=np.stack((~on_target[:,0,None]|np.zeros((N,32),bool),
                      on_target[:,1,None]|((actions[:,1,None]==BYPASS)&~blocked[:,5:])),axis=1)
        ok=success(d['amp'][k,fault,9:][:,None,:],d['step'][k,fault,9:][:,None,:],rev)
        z=dict(method=method,action=actions,prob=chosen.astype('f4'),
               answer=np.packbits(answers,axis=-1)[:,:,0],passed=ok.sum(2).astype('i1'))
        if arm in ('active','before'):
            z.update(value=value.astype('f4'),counts=raw.sum(-1).astype('i1'))
        if arm=='active':
            normal_loc=d['candidate'][4::5]
            normal_slot=np.minimum(normal_loc,4)
            npair=p.copy()
            npair[:,0]=(role==0)*d['normal_base']
            npair[:,1]=suppression(r,signal,config['profile'])*d['normal_base']
            nraw=np.stack([witness(npair[:,j],d['polarity'],d['coin'],d['wflip']) for j in (0,1)],1)
            nmethod=policy(rating(net,features(nraw)),d['normal_plan']>=0)
            nanswer=(~success(d['probe_amp'][k,normal_slot],d['probe_step'][k,normal_slot],False))^(d['probe_draw'][k,normal_slot]==0)
            nv=action_values(c[1],d['normal_x'],features(nanswer))
            z.update(normal_action=np.where(nmethod>0,1+nv.argmax(1),np.where(normal_loc<5,WAIT,0)).astype('i1'))
            mat=np.tile(d['decoder'],(N,2,1,1))
            mat[k,0,:,fault]*=-1
            u,v=np.where(actions==EDIT)
            mat[u,v,:,loc[u]]*=-1
            a=d['amp'][k,fault,9:].astype(float)
            obs=(d['code'].T[fault,None,:]*a[...,None]+d['noise'][k,fault,9:])/100
            proposal=obs[:,None]@mat
            assert np.all(abs(proposal).argmax(-1)==fault[:,None,None])
            vals=np.take_along_axis(proposal,fault[:,None,None,None],-1)[...,0]
            moves=4*(abs(vals[:,:,:,None]-GRID).argmin(-1)-12)
            moves[:,1]*=np.where((actions[:,1,None]==BYPASS)&~blocked[:,5:],-1,1)
            assert np.array_equal(ok,success(a[:,None,:].astype('i4'),moves,False))
            z.update(post=mat,transfer=np.packbits(ok,axis=-1))
        for key,data in z.items():
            name=arm+'_'+key
            if name not in d:
                d[name]=np.empty((4,)+data.shape,dtype=data.dtype)
            d[name][role]=data

def build(i):
    seed=ROWS[i]['seed']
    c=controllers(i)
    conf=settings(seed)
    env=environment(seed,c,conf)
    log=train(seed,c,conf,env)
    perm=train(seed,c,conf,env,True)
    change=int(conf['change'][0])
    snap={'final':snapshot(log,-1),'before':snapshot(log,change),
          'initial':snapshot(log,0),'shuffle':snapshot(perm,-1)}
    d=panel28(seed,c)
    for arm in ARMS:
        run_arm(d,c,conf,snap,arm)
    d.update(conf,**pref('live',log),**pref('null',perm))
    for key in ('fixture','internal','slot','plan','free','role'):
        d['stream_'+key]=env[key]
    h=hashlib.sha256()
    for key in sorted(log):
        if key.startswith('state_'):
            h.update(log[key][-1].tobytes())
    info=dict(ROWS[i],schema=1,weights=h.hexdigest(),dependencies=[digest(p) for p in sources(i)])
    return info,d

if __name__=='__main__':
    op,i=sys.argv[1],int(sys.argv[2])
    assert op in ('fit','verify') and 0<=i<len(ROWS)
    info,d=build(i)
    if op=='fit':
        save(path(i),info,d)
    meta,arrays=read(path(i))
    assert meta==info
    same(d,arrays)
    print(info['seed'],op,'OK',info['weights'],digest(path(i)),flush=True)
