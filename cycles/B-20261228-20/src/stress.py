"""Frozen 20D and 20E, no refitting the actor or belief model."""
import sys,hashlib
import numpy as np
from scipy.special import softmax
from metrics import get,paired,ci,write
from study import ROOT,POOL,read,save,same,path,summary,memory,sequence,action,apply,BITS,encode
VARIANTS=['equal','lure','blind']
POLICIES=['net','reliability','different']
def target(i):
    return ROOT/f"artifacts/stress_{POOL[i]['seed']}.zip"


def linear(state,truth):
    # Both matched orientations of each original scene belong to the same fold.
    learn=np.arange(len(state))%96<48
    u=state[learn]
    v=truth[learn]
    dx=u-u.mean(0)
    w=np.linalg.solve(dx.T@dx+np.eye(state.shape[1]),dx.T@(v-v.mean(0)))
    pred=(state[~learn]-u.mean(0))@w+v.mean(0)
    return pred


def frozen(seed,d,mem,trust,q):
    rng=np.random.default_rng(seed+21)
    a,b=d['a'],d['b']
    n=len(a)
    ix=np.arange(n)
    seq=sequence(d['snap'],d['distract'])
    cal=summary(d['cal_y'],d['cal_screen'],d['cal_reply'])
    series=[]
    for k in range(17):
        raw,state=memory(mem,seq[:k+2])
        c,_=action(q,raw,cal)
        post=apply(trust,raw,c,cal,d['responses'])
        pred=linear(state,np.column_stack([a,b]))
        series.append((raw,c,post,pred))
    u,v,w,l=map(np.array,zip(*series))
    assert np.array_equal(u[4].astype('f4'),d['logits'])
    assert np.array_equal(v[4],d['choices'][0])
    assert np.array_equal(w[4].astype('f4'),d['posterior'][0])
    assert np.array_equal(u[16].astype('f4'),d['long'])
    arrays=dict(delay=u.astype('f4'),choice=v.astype('i1'),after=w.astype('f4'),linear=l.astype('f4'))
    # Controlled calibration records. Counts, not chronology, enter the decision.
    outcomes=rng.integers(2,size=(n,12),dtype='i1')
    order=rng.random((n,12)).argsort(1)
    fault=rng.random((n,4))<1/6
    potential=np.stack([a,b],1)^fault[:,None,:]
    prob=softmax(u[4],1)@BITS
    obj=np.abs(prob-.5).argmin(1)
    choices=[]
    after=[]
    for label in VARIANTS:
        screen=outcomes^(order<(1 if label=='lure' else 2))
        independent=outcomes^(order>=10) if label!='blind' else screen
        for button in range(4):
            replies=np.repeat(screen[:,None,:],4,axis=1)
            replies[:,button]=independent
            features=summary(outcomes,screen,replies)
            resp=np.broadcast_to(b[:,None,:,None],(n,2,4,4)).copy()
            resp[:,:,:,button]=potential
            methods=[action(q,u[4],features)[0],4*obj+features[:,:,0].argmax(1),
                     4*obj+features[:,:,1].argmin(1)]
            for c in methods:
                choices.append(c)
                post=apply(trust,u[4],c,features,resp)
                after.append(post.argmax(2))
    arrays.update(cal_truth=outcomes,order=order.astype('i1'),fault=fault,
                  selected=np.array(choices,dtype='i1').reshape(3,4,3,n),
                  decision=np.array(after,dtype='i1').reshape(3,4,3,n,2))
    assert np.all(arrays['selected'][2]==arrays['selected'][2,0])
    return arrays


def run(i,mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    meta,a=read(path(i))
    file=target(i)
    if mode=='fit':
        assert not file.exists()
    d=get(a,'main')
    p=[get(a,j) for j in ('mem','trust','q')]
    data=frozen(meta['seed'],d,*p)
    m=dict(**POOL[i],variants=VARIANTS,policies=POLICIES,
           parent_sha256=hashlib.sha256(path(i).read_bytes()).hexdigest())
    if mode=='fit':
        save(file,m,data)
    z,y=read(file)
    assert m==z
    same(data,y)
    print(i,m['seed'],mode,'OK',m['parent_sha256'],hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)


def derive(root):
    delay,challenge=[],[]
    for i,info in enumerate(POOL):
        key=dict(group=info['group']+info['origin'],seed=info['seed'])
        d=get(read(path(i))[1],'main')
        s=read(target(i))[1]
        a,b=d['a'],d['b']
        truth=encode(np.stack([a,b],1))
        ix=np.arange(len(a))
        eval_y=np.column_stack([a,b])[ix%96>=48]
        for k in range(17):
            raw=s['delay'][k]
            z=paired(dict(a=a,b=b,l=raw),'l')
            c=s['choice'][k]
            good=(c<16)&(d['cal_role'][ix,c%4]==0)&(a!=b)[ix,c%16//4]
            decoded=(s['linear'][k]>.5)==eval_y
            delay.append(dict(**key,steps=k,two=z['two'],top=z['top'],quartets=z['quartets'],
                              informative=good.mean(),before=(raw.argmax(1)[:,None]==truth).mean(),
                              after=(s['after'][k].argmax(-1)==truth).mean(),linear8=decoded.all(1).mean(),
                              linear_a=decoded[:,:4].mean(),linear_b=decoded[:,4:].mean()))
        for v,name in enumerate(VARIANTS):
            for j,policy in enumerate(POLICIES):
                c=s['selected'][v,:,j].astype(int)
                independent=(c<16)&(c%4==np.arange(4)[:,None])
                useful=independent & (a!=b)[ix,c%16//4]
                ans=s['decision'][v,:,j]
                challenge.append(dict(**key,case=name,rule=policy,buy=(c<16).mean(),
                                      path=independent.mean(),informative=useful.mean(),
                                      exact=(ans==truth).mean(),passed=int(useful.mean()>=.75)))
    write(root/'delay.csv',delay)
    write(root/'challenge.csv',challenge)
    for name,rows,keys in [('delay',delay,['group','steps']),('challenge',challenge,['group','case','rule'])]:
        labels=list(dict.fromkeys(tuple(r[k] for k in keys) for r in rows))
        summary_rows=[]
        for values in labels:
            part=[r for r in rows if tuple(r[k] for k in keys)==values]
            for metric in list(part[0])[len(keys)+1:]:
                v=[r[metric] for r in part]
                summary_rows.append(dict(zip(keys,values),metric=metric,**ci(v),
                                         passed=sum(v) if metric=='passed' else ''))
        write(root/(name+'_means.csv'),summary_rows)

if __name__=='__main__':
    if sys.argv[1]=='tables':
        from pathlib import Path
        derive(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
    else:
        run(int(sys.argv[1]),sys.argv[2])
