"""One neural decision per stand, scored only after freezing a complete setting."""
from stand import *
import itertools
TABLE=np.array(list(itertools.product((-1,0,1),repeat=D)),dtype='int8')
SHORT=(TABLE!=0).sum(1)<=2
BLANK=np.flatnonzero((TABLE==0).all(1))[0]
def number(q):return (q.astype(int)+1)@(3**np.arange(5,-1,-1))
def loss(y,p):return np.mean((y-p)**2,axis=-1)
def score_all(coef,core):
    # Quadratic expansion of MSE. Zero action is an exception: keep original Z.
    a,b=coef.astype(float)
    err=a*core['x'].astype(float)+b*(core['base'].astype(float)+core['noise'])-core['y']
    mat=np.concatenate((err[:,None,:],b*core['dial'].astype(float)),axis=1)
    gram=(mat@mat.transpose(0,2,1))/err.shape[1]
    designs=np.column_stack((np.ones(len(TABLE)),TABLE))
    all_mse=gram.reshape(len(gram),-1)@(designs[:,None,:]*designs[:,:,None]).reshape(729,-1).T
    all_mse[:,BLANK]=loss(core['y'],a*core['x'].astype(float)+b*core['z'].astype(float))
    return all_mse
def regression(h,coef):
    # Simple additive model, estimated from independent one-dial probes on the same history.
    diff=coef[1]*(h['trial']-h['z'][:,None,:]).astype(float)
    delta=h['t']-coef[0]*h['x']-coef[1]*h['z']
    cov=diff@diff.transpose(0,2,1)+.0001*np.eye(D)
    u=np.linalg.solve(cov,diff@delta[:,:,None])[:,:,0]
    return np.clip(np.rint(u),-1,1).astype('int8')
def worlds(i):
    g=seed(i)
    rng=np.random.default_rng(g+21)
    order,signs=instrument(rng,N)
    rank=order.argsort(1)
    hist=sample(rng,N,L,D);new=sample(rng,N,F,0)
    idx=np.broadcast_to(np.arange(D),(N,D))
    perm=rng.random((N,D)).argsort(1)
    random_sign=rng.choice(np.array([-1,1],'int8'),size=(N,D))
    swapped=rng.choice(np.array([-1,1],'int8'),size=(N,D))
    return order,rank,signs,hist,new,idx,perm,random_sign,swapped
CASES=['normal','ok4','bad4','ok6','bad6','mixA','mixB']
def masks(case,rank):
    k=0 if case=='normal' else 6 if case.startswith('mix') else int(case[-1])
    j=rank<k
    if case.startswith('bad'):b=j
    elif case.startswith('mix'):b=rank<3 if case=='mixA' else rank>=3
    else:b=np.zeros_like(j)
    return j,b
def evaluate(i,learn):
    team=restore(seed(i),learn)
    coef=learn['coef']
    tq,usage=decode(learn['actions'])
    unique=np.bincount(number(tq).ravel(),minlength=729)
    assert not unique[~SHORT].any()
    order,rank,signs,hist,new,idx,perm,rs,swapped=worlds(i)
    digest0=hashlib.sha256();digest(digest0,hist,new)
    out=dict(order=order,signs=signs,perm=perm,random_sign=rs,swapped=swapped,training_counts=unique)
    out['streams_sha256']=np.frombuffer(digest0.digest(),dtype='uint8')
    for case in CASES:
        j,b=masks(case,rank)
        h=signals(hist,j,b,signs,idx)
        z=signals(new,j,b,signs,None)
        actions=decide(team,h)
        q=actions['q']
        n=(q!=0).sum(1)
        matched=np.take_along_axis((q!=0).astype('int8'),perm,axis=1)*rs
        assert np.array_equal(n,(matched!=0).sum(1))
        ideal=-signs*b.astype('int8')
        allm=score_all(coef,z)
        ref=np.arange(N)
        def risk(settings):return allm[ref,number(settings)]
        short=allm[:,SHORT]
        def prediction(q):return coef[0]*z['x']+coef[1]*reading(z,q)
        base=prediction(np.zeros_like(q))
        pred=prediction(q)
        y=z['y']
        assert np.allclose(loss(y,pred),risk(q),atol=2.e-6,rtol=2.e-6)
        d=dict(**actions,J=j,B=b,ideal=ideal,y=y,pred=pred,base=base,
               random=matched,normal_eq=regression(h,coef),
               old_mse=allm[:,BLANK],mse=risk(q),random_mse=risk(matched),
               short_mse=short.min(1),short_best=TABLE[SHORT][short.argmin(1)],
               oracle_mse=allm.min(1),oracle_best=TABLE[allm.argmin(1)],
               ideal_mse=risk(ideal),forced_mse=risk(actions['forced']),
               reversed_mse=risk(q*swapped),
               hist_XZT=np.stack([h['x'],h['z'],h['t']],axis=2),
               visible_stats=inputs(h)[1])
        d['regression_mse']=risk(d['normal_eq'])
        # Interaction invisible for single controls: shared power caps the total effect.
        raw=reading(z,q)
        unit=z['base']+z['noise']
        diluted=unit+(raw-unit)/np.maximum(1,n[:,None])
        d['capped_mse']=loss(y,coef[0]*z['x']+coef[1]*np.where(n[:,None]==0,z['z'],diluted))
        removed=np.full((N,D),-1.,float)
        for k in range(D):
            single=q.copy();single[:,k]=0
            active=q[:,k]!=0
            removed[active,k]=risk(single)[active]
        d['deleted_mse']=removed
        seen=unique[number(q)]>0
        d['novel']=(~seen)&(n>=3)
        halves=[loss(y[:,s],pred[:,s])<loss(y[:,s],base[:,s]) for s in (slice(64),slice(64,None))]
        d['worked']=d['novel']&(d['mse']<=.5*d['old_mse'])&halves[0]&halves[1]&(d['mse']<=.80*d['short_mse'])
        for count in (4,8,16,32):
            a=decide(team,h,count)
            d['q'+str(count)]=a['q'];d['mse'+str(count)]=risk(a['q'])
        no=decide(team,h,hide=True)
        d.update(no_q=no['q'],no_gate=no['run'],no_mse=risk(no['q']))
        for k,v in d.items():out[case+'/'+k]=v
    for m,r in [('ok4','bad4'),('ok6','bad6'),('mixA','mixB')]:
        for tag in ('no_q','no_gate','base'):
            assert np.array_equal(out[m+'/'+tag],out[r+'/'+tag])
        assert np.array_equal(out[m+'/hist_XZT'][:,:,:2],out[r+'/hist_XZT'][:,:,:2])
        for a,b in [(m,r),(r,m)]:
            j,mask=masks(a,rank)
            h=signals(hist,j,mask,signs,idx)
            _,other=masks(b,rank)
            h2=signals(hist,j,other,signs,idx)
            assert np.array_equal(h['trial'],h2['trial'])
            h['t']=h2['t']
            moved=decide(team,h)
            for tag in ('run','q'):
                assert np.array_equal(moved[tag],out[b+'/'+tag])
    return out

def metrics(i,d,case):
    p=case+'/'
    def v(k):return d[p+k]
    q=v('q');n=(q!=0).sum(1)
    y=v('y');pred=v('pred');base=v('base')
    e=(base>=0)!=(y>=0)
    f=(pred>=0)!=(y>=0)
    exact=(q==v('ideal')).all(1)
    necessary=((v('deleted_mse')>v('mse')[:,None])|(q==0)).all(1)&(n>0)
    row=dict(seed=seed(i),case=case,probe=v('run').mean(),moved=(n>0).mean(),number=n.mean(),
             novel=v('novel').mean(),worked=v('worked').mean(),exact=exact.mean(),
             necessary=necessary.mean(),forced_exact=(v('forced')==v('ideal')).all(1).mean(),
             old_accuracy=1-e.mean(),accuracy=1-f.mean(),old_errors=int(e.sum()),
             corrected=int((e&~f).sum()),spoiled=int((~e&f).sum()),
             cost=(.03*v('run')+.01*n).mean(),no_probe_info=v('no_gate').mean())
    for k in ['old_mse','mse','random_mse','short_mse','oracle_mse','ideal_mse','forced_mse',
              'regression_mse','reversed_mse','capped_mse','no_mse','mse4','mse8','mse16','mse32']:
        row[k]=v(k).mean()
    row.update(old_gain=row['old_mse']-row['mse'],short_gain=row['short_mse']-row['mse'],
               random_gain=row['random_mse']-row['mse'])
    return row
def criteria(rows):
    x={r['case']:r for r in rows}
    switch=novel=better=True
    for k in ['4','6']:
        b=x['bad'+k]
        switch=bool(switch and b['probe']>=.75 and x['ok'+k]['probe']<=.25)
        novel=bool(novel and b['worked']>=.60)
        better=bool(better and b['mse']<=.6*min(b['old_mse'],b['random_mse']) and b['mse']<b['short_mse'])
    mixed=(x['mixA']['exact']+x['mixB']['exact'])/2
    return dict(seed=x['normal']['seed'],observation=int(switch),new_program=int(novel),
                advantage=int(better),mixed_exact=mixed,localization=int(mixed>=.5),
                joint=int(switch and novel and better and mixed>=.5))
def run(i,mode):
    g=seed(i);a=Path(f'artifacts/fit_{g}.zip');b=Path(f'artifacts/test_{g}.zip')
    assert mode in ('fit','verify')
    if mode=='fit':assert not a.exists() and not b.exists()
    w,stream,views=train(i,read(a)[0]['actions'] if mode=='verify' else None)
    if mode=='fit':dump(a,dict(seed=g,batch=B,steps=STEPS,calibration=g+7,train=g+11,random_sha256=stream,
                 visible_sha256=views,eps=EPS,hidden_at=[1,700,1400]),w)
    u,m=read(a);same(w,u);assert stream==m['random_sha256'] and views==m['visible_sha256']
    d=evaluate(i,u)
    if mode=='fit':dump(b,dict(seed=g,world=g+21,n=N,history=L,fresh=F,cases=CASES),d)
    same(d,read(b)[0])
    print(i,g,mode,'exact array match, T swap, invisible-label and short-route checks OK',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
