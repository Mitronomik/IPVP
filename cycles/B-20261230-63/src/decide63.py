"""One-way writer with no query input. Answers read only serialized surviving events."""
import struct
from train63 import (RUNS,READER,STORE,MODE,OP,SLOT,WIDE,BIND,HOLD,sel,net,seal,
                     load_models,np,bank,sources,policy,natural,encode,filehash,
                     ProcessPoolExecutor,sys)
GROUPS = ('free64','free256','partial','switches')
ARMS = ('agent','full','clear','recent','sham','zero','external')


def condition(rng,p,allowed):
    result = np.full(p.shape[:-1],-1,dtype='i1')
    valid = np.array(allowed)
    while (result<0).any():
        left = result<0
        draw = net.sample(p[left],rng.random(left.sum()))
        result[left] = np.where(np.isin(draw,valid),draw,-1)
    return result


def partial(rng,actor):
    n = 256
    m = (rng.permutation(n)%2).astype('i1')
    a = rng.integers(3,size=n,dtype='i1')
    p = net.probabilities(rng.integers(256,size=(n,64,3),dtype='u1')/255.,actor)
    c = net.sample(p,rng.random((n,64)))
    c[:,32] = condition(rng,p[:,32],[0,1])
    c[:,47] = condition(rng,p[:,47],[2])
    c = c.repeat(2,0)
    order = rng.integers(2,size=n,dtype='i1')
    for j in (0,1):
        c[2*np.arange(n)+(j^order),0] = condition(rng,p[:,0],[j])
    dst = np.tile((a[:,None]+2)%3,(1,64))
    dst[:,0] = dst[:,32] = a
    dst[:,47] = (a+1)%3
    m = m.repeat(2)
    s = (dst.repeat(2,0)-m[:,None]*(c==2))%3
    b = np.zeros_like(c)
    b[:,0] = 1
    return encode(m,s,b,c),rng.integers(3,size=n,dtype='i1').repeat(2)


def switches(rng,actor):
    n = 512
    m = (rng.permutation(n)%2).astype('i1')
    s = rng.integers(3,size=(n,64),dtype='i1')
    p = net.probabilities(rng.integers(256,size=(n,64,3),dtype='u1')/255.,actor)
    c = np.column_stack((condition(rng,p[:,0],[0,1]),condition(rng,p[:,1:],[2])))
    return encode(m,s,np.zeros_like(c),c),rng.integers(3,size=n,dtype='i1')


def cases(line,b,actor):
    for i,tag in enumerate(GROUPS):
        rng = np.random.default_rng([635,line,i])
        if i<2:
            e,q = natural(rng,512,[64,256][i],actor,True)
        elif i==2:
            e,q = partial(rng,actor)
        else:
            e,q = switches(rng,actor)
        rep = 2 if tag=='partial' else 1
        pairs = sources(rng,{line:b},np.full(len(e)//rep,line)).repeat(rep,0)
        yield tag,e,q,pairs


def compile_gate(g):
    return [(np.flatnonzero(z).tolist(),np.flatnonzero(add).tolist(),int(op))
            for z,add,op in zip(g,BIND,OP)]


def write(events,plan):
    queues = [bytearray() for _ in range(3)]
    total,peak = 0,6
    for k in events:
        drop,add,op = plan[k]
        for j in drop:
            queues[j].clear()
        for j in add:
            queues[j].append(op)
        size = 6+sum(map(len,queues))
        peak = max(peak,size)
        total += size
    return struct.pack('<3H',*map(len,queues))+b''.join(queues),total,peak


def decode(blob):
    lens = struct.unpack_from('<3H',blob)
    pos = 6
    for n in lens:
        yield np.frombuffer(blob,'u1',n,pos)
        pos += n
    assert pos==len(blob)


def answer(blobs):
    queues = [a for blob in blobs for a in decode(blob)]
    lengths = np.array(list(map(len,queues)))
    cmd = np.zeros((len(queues),lengths.max()),dtype='i1')
    for row,v in zip(cmd,queues):
        row[:len(v)] = v
    return sel.act(READER,cmd,np.arange(cmd.shape[1])<lengths[:,None]).reshape(-1,3)


def online(e,g):
    plan = compile_gate(g)
    blobs,total,peak = zip(*(write(iter(row),plan) for row in e))
    return dict(agent=answer(blobs),payload=np.frombuffer(b''.join(blobs),'u1'),
                size=np.array(list(map(len,blobs)),dtype='u2'),
                total=np.array(total,dtype='i4'),peak=np.array(peak,dtype='u2'))


def simulate(e,mask):
    return np.column_stack([sel.act(READER,OP[e],mask[:,:,j]) for j in range(3)])


def surviving(e,g):
    pos = np.arange(e.shape[1])[None,:,None]
    last = np.where(g[e],pos,-1).max(1)
    return BIND[e]&(pos>=last[:,None,:])


def controls(e,strategies):
    # This block is separate from the writer. Cache only byte-identical policies.
    full = simulate(e,BIND[e])
    oracle = BIND&(OP[:,None]!=2)
    cache = {np.zeros_like(BIND).tobytes():full}
    def ctrl(g):
        if g.tobytes() not in cache:
            cache[g.tobytes()] = simulate(e,surviving(e,g))
        return cache[g.tobytes()]
    data = dict(full=full,clear=ctrl(BIND),external=ctrl(oracle))
    for k in ['zero','sham']:
        data[k] = np.stack([ctrl(p[k]) for p in strategies])
    return data


def job(arg):
    line,mode = arg
    actor = load_models()['actor']
    b = bank(line)
    strategies = [policy(k) for k in RUNS]
    out = {}
    for tag,e,q,pairs in cases(line,b,actor):
        d = dict(events=e,query=q,pairs=pairs)
        for i,p in enumerate(strategies):
            res = online(e,p['agent'])
            for k,v in res.items():
                d[k+str(i)] = v
        d.update(controls(e,strategies))
        recent = []
        for i in range(len(RUNS)):
            n = d['size'+str(i)].astype(int)
            use = np.arange(e.shape[1])[None,:]>=e.shape[1]-n[:,None]
            recent.append(simulate(e,BIND[e]&use[:,:,None]))
        d['recent'] = np.stack(recent)
        out.update({tag+'__'+k:v for k,v in d.items()})
    return seal('choices_'+str(line),out,dict(bank=b['parent'],line=line,
             models=[filehash(STORE/f'model_{k}.zip') for k in RUNS]),mode)


def unpack(d,tag):
    return {k[len(tag)+2:]:v for k,v in d.items() if k.startswith(tag+'__')}


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    with ProcessPoolExecutor(5) as pool:
        for report in pool.map(job,[(k,sys.argv[1]) for k in HOLD]):
            print(report,flush=True)
