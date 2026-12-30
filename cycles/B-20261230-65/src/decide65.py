"""Generate and freeze held-out observations, compressed records and decisions."""
from train65 import (RUNS,STORE,HOLD,OLD,LAWS,OP,MODE,BIND,net,read,seal,filehash,bank,
                     natural,sources,load_models,get_codec,sub,record,refit,np,
                     ProcessPoolExecutor,sys)
from train63 import encode
from decide63 import condition
GROUPS = ('first','last','free64','free1024','empty')


def targeted(rng,actor,tag):
    n = 256
    m = (rng.permutation(n)%2).astype('i1')
    q = rng.integers(3,size=n,dtype='i1')
    prob = net.probabilities(rng.integers(256,size=(n,64,3),dtype='u1')/255.,actor)
    c = net.sample(prob,rng.random((n,64)))
    dst = (q[:,None]+rng.integers(1,3,size=c.shape,dtype='i1'))%3
    if tag!='empty':
        dst[:,2] = dst[:,36] = q
        order = rng.integers(2,size=n,dtype='i1')
        c = c.repeat(2,0)
        operations = ((2,1),(0,1)) if tag=='first' else ((0,2),(1,1))
        for j,(a,b) in enumerate(operations):
            ix = 2*np.arange(n)+(j^order)
            c[ix,2] = condition(rng,prob[:,2],[a])
            c[ix,36] = condition(rng,prob[:,36],[b])
        dst,m,q = [v.repeat(2,0) for v in (dst,m,q)]
    s = (dst-m[:,None]*(c==2))%3
    return encode(m,s,np.zeros_like(c),c),q


def cases(line,actor,b):
    for i,tag in enumerate(GROUPS):
        rng = np.random.default_rng([658,line,i])
        if tag in ('first','last','empty'):
            e,q = targeted(rng,actor,tag)
        else:
            e,q = natural(rng,256,64 if tag=='free64' else 1024,actor,True)
        n = len(e)
        rep = n//256
        s = rng.integers(2,size=256,dtype='i1').repeat(rep)
        p = sources(rng,{line:b},np.full(256,line)).repeat(rep,0)
        data = dict(e=e,q=q,s=s,pairs=p)
        if rep==1:
            tail,_ = natural(rng,n,17,actor)
            tail = tail%18+MODE[e[:,:1]]*18
            if tag=='empty':
                dst = (q-MODE[e[:,0]]*(OP[tail[:,0]]==2))%3
                tail[:,0] = MODE[e[:,0]]*18+dst*6+OP[tail[:,0]]
            data['tail'] = tail
            data['coin'] = rng.integers(2,size=(2,n,3,2),dtype='i1')
        yield tag,data


def make_table(d):
    # All legal one-byte records and all six prompts, with no side information.
    x = np.arange(64,dtype='u1').repeat(6)[:,None]
    q = np.tile(np.repeat(np.arange(3),2),64)
    s = np.tile([0,1],192)
    return refit(sub(d,'reader'),x,q,s).reshape(64,3,2)


def deploy(line,mode):
    actor = load_models()['actor']
    b = bank(line)
    out,parents,models = {},{},{}
    for k in RUNS:
        for law in LAWS:
            path = STORE/f'fit_{k}_{law}.zip'
            _,d = read(path)
            parents[path.stem] = filehash(path)
            models[k,law] = (get_codec(d),make_table(d),int(d['value_choice'][0]),
                            int(d['sham_choice'][0]))
    for tag,case in cases(line,actor,b):
        e = case['e']
        old = OLD.stream(e)
        stages = [('pre',old)]
        if 'tail' in case:
            post = OLD.merge(old,OLD.stream(case['tail']))
            stages.append(('post',post))
        else:
            assert np.array_equal(old[::2],old[1::2])
        record(out,tag,case)
        for label,legacy in stages:
            record(out,tag+'_'+label,dict(byte=legacy,keep=OLD.decode(legacy)))
        for law in (LAWS if 'tail' in case else (tag,)):
            for k in RUNS:
                codec,table,choice,sham = models[k,law]
                extra = codec.stream(e) if codec is not None else None
                for label,legacy in stages:
                    result = dict(read=table[legacy[:,0]])
                    opts = [OLD.decode(legacy),result['read']]
                    if codec is not None:
                        if label=='post':
                            extra = codec.merge(extra,codec.stream(case['tail']))
                        result.update(aux=extra,candidate=codec.decode(extra))
                        opts.append(result['candidate'])
                    # Even for discarded candidates we archive shadow decisions, outside deployed memory.
                    result['agent'] = opts[choice]
                    result['sham'] = opts[sham]
                    if 'tail' not in case:
                        result['swap'] = opts[choice][np.arange(len(e))^1] if choice==2 else opts[choice]
                    record(out,f'{tag}_{law}_{k}_{label}',result)
    return seal('choices_'+str(line),out,dict(bank=b['parent'],line=line,models=parents),mode)


def job(arg):
    return deploy(*arg)


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    with ProcessPoolExecutor(5) as pool:
        for row in pool.map(job,[(line,sys.argv[1]) for line in HOLD]):
            print(row,flush=True)
