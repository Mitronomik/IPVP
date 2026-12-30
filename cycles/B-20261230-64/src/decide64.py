"""Blind held-out decisions, before reading any active-version response."""
from train64 import (ROOT,PARENT,STORE,RUNS,READER,BIND,SLOT,OP,HOLD,MODE,net,load_models,
                     load,bank,read,seal,filehash,np,natural,sources,ProcessPoolExecutor,sys)
from train63 import encode,sel,policy
from decide63 import condition,unpack as old_group,surviving
from codec64 import Codec,combine,blocks
GROUPS = ('toggle64','toggle256','toggle1024','mixed','archive','redirect')
PRIOR = policy(630)['agent']


def toggles(t,rng,n,m,actor,suffix=False):
    p = net.probabilities(rng.integers(256,size=(n,t,3),dtype='u1')/255.,actor)
    c = condition(rng,p,[2]) if not suffix else np.column_stack((
            condition(rng,p[:,:-1],[2]),condition(rng,p[:,-1],[0,1])))
    slots = rng.integers(3,size=(n,t),dtype='i1')
    return encode(m,slots,np.zeros_like(c),c)


def cases(line,b,actor):
    for i,tag in enumerate(GROUPS[:-1]):
        rng = np.random.default_rng([645,line,i])
        n = 512 if tag=='archive' else 256
        if tag=='archive':
            d = old_group(read(PARENT/'artifacts'/f'choices_{line}.zip')[1],'switches')
            e,q,p = d['events'],d['query'],d['pairs']
        else:
            p = sources(rng,{line:b},np.full(n,line))
            if tag=='mixed':
                e,q = natural(rng,n,256,actor,True)
            else:
                mode = (rng.permutation(n)%2).astype('i1')
                e = toggles((64,256,1024)[i],rng,n,mode,actor)
                q = rng.integers(3,size=n,dtype='i1')
        tail = toggles(17,rng,n,MODE[e[:,0]],actor,True)
        start = rng.integers(2,size=n,dtype='i1')
        yield tag,e,tail,p,q,start
        if tag=='toggle256':
            v = e.copy()
            pos = rng.integers(128,size=n)
            idx = np.arange(n),pos
            v[idx] += np.where(SLOT[e[idx]]==2,-12,6).astype('i1')
            yield 'redirect',v,tail,p,q,start


def baseline(e,keep):
    n = len(e)
    c = OP[e].repeat(3,0)
    mask = keep.transpose(0,2,1).reshape(3*n,-1)
    # Start A is the original reader's default. Prepend B only for the B context.
    a = sel.act(READER,c,mask)
    initial = np.ones((3*n,1),dtype='i1')
    b = sel.act(READER,np.c_[initial,c],np.c_[initial.astype(bool),mask])
    return np.column_stack((a,b)).reshape(n,3,2)


def records(codec,sham,e,tail):
    parts = blocks(codec,e)
    merged = combine(codec,parts)
    merged['stream'] = codec.stream(e)
    suffix = codec.encode(tail)
    d = dict(parts=np.stack(parts,axis=1),tail_blob=suffix)
    for k,v in merged.items():
        d[k+'_blob'] = v
        d[k] = codec.decode(v)
    # Only the serialized summaries are handed to the continuation.
    d['continued_blob'] = codec.merge(merged['main'].copy(),suffix.copy())
    d['continued'] = codec.decode(d['continued_blob'])
    d['sham'] = sham.decode(combine(sham,blocks(sham,e))['main'])
    d['only_a'] = d['main'][:,:,:1].repeat(2,axis=2)
    return d


def job(arg):
    line,mode = arg
    actor = load_models()['actor']
    b = bank(line)
    codecs = [(Codec(load(k),BIND,OP),Codec(load(k,True),BIND,OP)) for k in RUNS]
    out = {}
    for tag,e,tail,p,q,start in cases(line,b,actor):
        d = dict(e=e,tail=tail,pairs=p,query=q,start=start)
        rows = [records(codec,sham,e,tail) for codec,sham in codecs]
        d.update({k:np.stack([r[k] for r in rows]) for k in rows[0] if k!='parts' and not k.endswith('_blob')})
        # The number of bytes can differ between models.
        for i,row in enumerate(rows):
            d.update({k+str(i):v for k,v in row.items() if k=='parts' or k.endswith('_blob')})
        for key,x in [('before',e),('after',np.c_[e,tail])]:
            keep = surviving(x,PRIOR)
            d['bytes_'+key] = 6+keep.sum((1,2))
            d['prior_'+key] = baseline(x,keep)
            if np.array_equal(keep,BIND[x]):
                d['full_'+key] = d['prior_'+key]
            else:
                d['full_'+key] = baseline(x,BIND[x])
        out.update({tag+'__'+k:v for k,v in d.items()})
    return seal('choices_'+str(line),out,dict(bank=b['parent'],line=line,
        archive=filehash(PARENT/'artifacts'/f'choices_{line}.zip'),
        prior=filehash(PARENT/'artifacts/model_630.zip'),
        models=[filehash(STORE/f'model_{k}.zip') for k in RUNS]),mode)


def unpack(d,tag):
    return {k[len(tag)+2:]:v for k,v in d.items() if k.startswith(tag+'__')}


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    with ProcessPoolExecutor(5) as pool:
        for report in pool.map(job,[(k,sys.argv[1]) for k in HOLD]):
            print(report,flush=True)
