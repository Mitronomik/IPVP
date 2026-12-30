"""Generate and freeze all decisions without looking up test outcomes."""
from train62 import (RUNS,STORE,HOLD,OLD,read,matched,np,stream,sources,bank,raw,
                     sel,net,seal,load_models,load,choose,filehash,ProcessPoolExecutor,sys)
GROUPS = ('early','short','late','linked','extra','free','free_link','archive')
FREE = ('free','free_link')
ARMS = ('policy','old','new','open','last','random','local','swap','sham')


def histories(seed,b,actor):
    rng = np.random.default_rng([seed,627])
    s,_,c,q,_ = matched(rng,3,actor)
    p = sources(rng,{seed:b},np.full(len(q),seed))
    s,q,p = [v.repeat(2,0) for v in (s,q,p)]
    zero = np.zeros_like(q)
    one = zero+1
    yield 'early',s,c,q,zero,p
    yield 'short',s[:,:12],c[:,:12],q,zero,p
    yield 'late',np.roll(s,-9,1),np.roll(c,-9,1),q,zero,p
    yield 'linked',raw(s,c,one),c,q,one,p
    _,_,tail,_ = stream(rng,256,64,actor)
    tail_s = (q[::2,None]+rng.integers(1,3,size=tail.shape,dtype='i1'))%3
    yield 'extra',np.c_[s,tail_s.repeat(2,0)],np.c_[c,tail.repeat(2,0)],q,zero,p
    s,_,c,q = stream(rng,512,64,actor)
    p = sources(rng,{seed:b},np.full(len(q),seed))
    yield 'free',s,c,q,zero,p
    yield 'free_link',s,c,q,one,p
    d = read(OLD/f'decisions_{seed}.zip')[1]
    s,q,p = [d['delay64_'+k].repeat(2,0) for k in ('slots','query','pairs')]
    yield 'archive',s,d['delay64_commands'],q,zero,p


def policy(w,route,reader,s,c,q,m):
    x = sel.features(s,q,m)
    value = choose(x,route)
    use = value[:,1]-value[:,0]>.02
    a = np.empty(len(s),dtype='i1')
    if use.any():
        a[use] = sel.act(w,c[use],sel.mask(w,s[use],c[use],q[use],m[use]))
    old = ~use
    if old.any():
        a[old] = net.remember(s[old],c[old],q[old],reader).argmax(1)
    return a,use,value


def controls(vars,reader,s,c,q,m,old,order,other):
    w,route,perm = vars
    a,use,value = policy(w,route,reader,s,c,q,m)
    perm_value = choose(sel.features(s,q,m),perm)
    sham = perm_value[:,1]-perm_value[:,0]>.02
    mask = sel.mask(w,s,c,q,m)
    n = mask.sum(1,keepdims=True)
    def act(keep):
        return sel.act(w,c,keep)
    new = act(mask)
    assert np.array_equal(a,np.where(use,new,old))
    return dict(policy=a,use=use,value=value,perm=perm_value,new=new,
        open=act(np.ones_like(mask)),last=act(np.arange(s.shape[1])>=s.shape[1]-n),
        random=act(order<n),local=act(s==q[:,None]),swap=np.where(use,new[other],old[other]),
        sham=np.where(sham,new,old),mask=np.packbits(mask,axis=1))


def job(job):
    seed,mode = job
    models = load_models()
    trained = [load(k) for k in RUNS]
    b = bank(seed)
    arrays = {}
    rng = np.random.default_rng([seed,628])
    for name,s,c,q,m,p in histories(seed,b,models['actor']):
        old = net.remember(s,c,q,models['reader']).argmax(1).astype('i1')
        d = dict(s=s,c=c,q=q,m=m,p=p,old=old)
        paired = name not in FREE
        rep = 2 if paired else 1
        order = rng.random((len(s)//rep,s.shape[1])).argsort(1).repeat(rep,0)
        other = np.arange(len(s))^1 if paired else np.roll(np.arange(len(s)),1)
        rows = [controls(v,models['reader'],s,c,q,m,old,order,other) for v in trained]
        for k in rows[0]:
            d[k] = np.stack([r[k] for r in rows])
        if not paired:
            del d['swap']
        arrays.update({name+'__'+k:v for k,v in d.items()})
    return seal('choices_'+str(seed),arrays,dict(line=seed,bank=b['parent'],
                models=[filehash(STORE/f'model_{k}.zip') for k in RUNS],
                archive=filehash(OLD/f'decisions_{seed}.zip')),mode)


def unpack(d,name):
    return {k[len(name)+2:]:v for k,v in d.items() if k.startswith(name+'__')}


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    with ProcessPoolExecutor(5) as pool:
        for report in pool.map(job,[(k,sys.argv[1]) for k in HOLD]):
            print(report,flush=True)
