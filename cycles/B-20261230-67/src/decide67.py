"""Generate new questions and freeze all decisions before the external readout."""
from train67 import (sys,np,B65,B66,STORE,HOLD,RUNS,LAWS,load_models,load,read,
                     sub,record,seal,filehash,bank,sources,targeted,damage,channels,
                     Revised,OLD,get_codec,rates,issue,revise)

GROUPS = ('fresh','noisy','silent','repeat')
KINDS = ('context','scalar','shuffled')


def trials(line,j,actor,b,codec):
    law = LAWS[j]
    rng = np.random.default_rng([6702,line,j])
    e,q = targeted(rng,actor,law)
    s = rng.integers(2,size=256,dtype='i1').repeat(2)
    pairs = sources(rng,{line:b},np.full(256,line)).repeat(2,0)
    old,aux = OLD.stream(e),codec.stream(e)
    assert np.array_equal(old[::2],old[1::2])
    state = np.arange(4,dtype='i1').repeat(256)
    d = damage(rng,np.tile(aux,(4,1)),state)
    bits = channels(Revised(650,law),np.tile(old,(4,1)),d,np.tile(q,4),np.tile(s,4))
    flip = (rng.random((len(state),3,12))<.1)&(state[:,None,None]==np.arange(3)[None,:,None])
    d.update(e=e,q=q,s=s,pairs=pairs,old=old,aux=aux,bits=bits,flip=np.packbits(flip,2).repeat(2,0))
    return d


def inputs(d,group):
    h = rates(d)
    if group=='noisy':
        h = rates(dict(key=d['key'],past=d['past']^d['flip']))
    elif group=='silent':
        h[-512:] = h[:512]
    return d['bits'],h


def decide(bits,h,model,w):
    a = issue(bits,h,model)
    out = {k:a[k] for k in ('a','p','route','reply')}
    for kind in KINDS:
        p = revise(a,sub(w,kind),kind)
        out[kind] = p
        out[kind+'_a'] = np.where(p<.75,2,a['a']).astype('i1')
    return out


def deploy(mode):
    models = load()
    actor = load_models()['actor']
    critics = {k:read(STORE/f'fit_{k}.zip')[1] for k in RUNS}
    codecs = [get_codec(read(B65/f'fit_650_{law}.zip')[1]) for law in LAWS]
    for line in HOLD:
        b = bank(line)
        path = B66/f'choices_{line}.zip'
        _,prev = read(path)
        out = {}
        for j,law in enumerate(LAWS):
            fresh = trials(line,j,actor,b,codecs[j])
            record(out,law,fresh)
            for group in GROUPS:
                d = sub(prev,law) if group=='repeat' else fresh
                bits,h = inputs(d,group)
                for k in RUNS:
                    a = decide(bits,h,models[k],critics[k])
                    if group=='repeat':
                        original = sub(prev,f'{law}_{k}_agent')
                        for field in ('a','route','reply'):
                            np.testing.assert_array_equal(original[field],a[field])
                        np.testing.assert_array_equal(original['p'].max(1),a['p'].astype('f4'))
                    record(out,f'{law}_{group}_{k}',a)
        seal(f'choices_{line}',out,dict(line=line,bank=b['parent'],prev=filehash(path),
             models=[filehash(STORE/f'fit_{k}.zip') for k in RUNS]),mode)
    matched(mode)


def match(a,p,new):
    # Reject the same number as the critic. Stable ties use the existing row order.
    z = a.copy()
    ix = np.flatnonzero(a!=2)
    n = len(ix)-(new!=2).sum()
    assert n>=0
    z[ix[np.argsort(p[ix],kind='stable')[:n]]] = 2
    return z


def matched(mode):
    blocks = [read(STORE/f'choices_{line}.zip')[1] for line in HOLD]
    out = {}
    for law in LAWS:
        for group in GROUPS:
            for k in RUNS:
                name = f'{law}_{group}_{k}'
                a,p,new = [np.concatenate([d[name+'__'+field] for d in blocks])
                           for field in ('a','p','context_a')]
                out[name] = match(a,p,new).reshape(len(HOLD),-1)
    seal('matched',out,dict(lines=HOLD),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    deploy(mode)
