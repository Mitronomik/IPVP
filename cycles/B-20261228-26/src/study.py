"""One case is an entire closed-loop episode, from history to a real column edit."""
import hashlib,sys
import numpy as np
from world import ROOT,POOL,source,sha,parent,panel,feedback,states,examine,save,read,same,success
from agent import fit,choose,apply

def exam(seed,a,b,editor,selector,choose=choose,apply=apply):
    d=panel(seed+150,a,b)
    bits,reports=feedback(d)
    h=bits.mean(-1)
    o=reports.mean(-1)
    p,v=choose(editor,selector,h)
    n=len(p)
    k=np.arange(n)
    assert np.all(p.reshape(-1,4)[:,:3]==p.reshape(-1,4)[:,:1])
    d.update(code=a,decoder=b,history=bits,offers=reports,values=v)
    def run(name,h,o,plan,loc=None):
        pos,t,q=apply(editor,h,plan,o)
        if loc is not None:
            pos=loc
        d[name+'_plan']=plan.astype('i1')
        d[name+'_loc']=pos.astype('i1')
        if name=='active':
            d.update(received=t,edit_value=q)
            old,new=states(b,d,pos)
            d['pre'],d['post']=old,new
            for stage,state in (('pre',old),('post',new)):
                st,ok,err=examine(a,b,d,state)
                d[stage+'_future']=st
                d[stage+'_ok']=np.packbits(ok,axis=-1)
                d[stage+'_mixed']=err
    run('active',h,o,p)
    run('skip',h,o,10+v[:,10:].argmax(1))
    # Rerandomize the schedule, retaining the exact original count for both routes.
    run('schedule',h,o,p[d['perm']])
    run('repeat',h,o,np.where(p<10,2*(p//2),p))
    swapped=k.reshape(-1,4)[:,[1,0,2,3]].ravel()
    run('swap',h,o[swapped],p)
    stable=h[4*(k//4)+3]
    run('stable',stable,o,choose(editor,selector,stable)[0])
    null=np.zeros_like(h)
    run('blind',null,np.zeros_like(o),choose(editor,selector,null)[0])
    shared=o.copy()
    shared[1::4,:,1]=o[1::4,:,0]
    run('shared',h,shared,p)
    raw,tests=feedback(d,2)
    noisy=raw.mean(-1)
    run('noisy',noisy,tests.mean(-1),choose(editor,selector,noisy)[0])
    slot=h.argmax(1)
    test=h[k,slot]>=.75
    rule=np.where(test,slot*2+1,15)
    run('rule',h,o,rule,np.where(test&(o[k,slot,1]>=.6),slot,5))
    # External compensation only. Signed commands sent by the same broken decoder.
    flip=np.arange(5)[None,:,None]==d['active_loc'][:,None,None]
    d['outside_ok']=np.packbits(success(d['amp'][k//4,:,9:],d['pre_future'],flip),axis=-1)
    return d

def run(i,op):
    assert i in range(len(POOL)) and op in ['fit','verify']
    meta=POOL[i].copy()
    seed=meta['seed']
    path=ROOT/f'artifacts/loop_{seed}.zip'
    if op=='fit':
        assert not path.exists()
    a,b=parent(meta)
    editor,selector,d=fit(seed,a,b)
    h=hashlib.sha256()
    for model in (editor,selector):
        for _,w in sorted(model.items()):
            h.update(w.tobytes())
    meta.update(weights=h.hexdigest(),parent_sha=sha(source(meta)),schema=1)
    d.update(exam(seed,a,b,editor,selector))
    if op=='fit':
        save(path,meta,d)
    saved,arrays=read(path)
    assert saved==meta
    same(d,arrays)
    print(i,seed,op,'OK',meta['weights'],sha(path),flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
