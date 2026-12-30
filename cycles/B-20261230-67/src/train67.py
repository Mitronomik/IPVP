"""Frozen B66 agents produce selective feedback. No simulator state enters the critic."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261230-66'/'src'))
from train66 import (STORE as B66,B65,RUNS,PRICE,TRAIN,HOLD,net,read,save,same,
                     record,sub,filehash,Revised,OLD,get_codec,load_models,bank,
                     sources,measure,environment_target,targeted,damage,channels,
                     before,rates,plan,choose)
from decide66 import load,LAWS
STORE = ROOT/'artifacts'
VARIANTS = ('context','scalar','shuffled','null')


def seal(name,data,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    print(name,len(r),filehash(path),flush=True)


def stream(stage,n,actor,banks,codec):
    rng = np.random.default_rng([6700,stage])
    events,prompts = zip(*(targeted(rng,actor,'first') for _ in range(n//256)))
    e,q = np.concatenate(events),np.concatenate(prompts)
    s = rng.integers(2,size=n,dtype='i1').repeat(2)
    old,aux = OLD.stream(e),codec.stream(e)
    assert np.array_equal(old[::2],old[1::2])
    state = rng.integers(4,size=n,dtype='i1')
    env = damage(rng,aux,state)
    ix = 2*np.arange(n)+rng.integers(2,size=n)
    d = {k:v[ix] for k,v in env.items()}
    y = environment_target('first',e[ix],q[ix],s[ix],None)
    ids = rng.choice(np.array(TRAIN,dtype='i4'),size=n)
    pairs = sources(rng,banks,ids)
    bits = channels(Revised(650,'first'),old[ix],d,q[ix],s[ix])
    d.update(ids=ids,pairs=pairs,old=old[ix],q=q[ix],s=s[ix],bits=bits,state=state)
    return d,y


def issue(bits,history,models):
    planner,terminal = models
    x = before(bits[:,0],history)
    r,_ = plan(x,planner)
    reply = bits[np.arange(len(r)),r]
    a,p = choose(x,r,reply,terminal)
    count = np.rint(6*(1+history)).astype('i1')
    return dict(a=a,p=p.max(1),route=r,reply=reply,count=count)


def experience(d,y,banks,models,k,stage):
    a = issue(d['bits'],rates(d),models)
    used = a['a']!=2
    code = np.full(len(y),-1,dtype='i1')
    code[used],_ = measure(banks,d['ids'][used],d['pairs'][used],y[used],a['a'][used])
    null = np.random.default_rng([6701,k,stage]).random(len(y))<a['p']
    a.update(code=code,null=np.where(used,null,-1).astype('i1'))
    return a


def features(p,count,route,reply,kind):
    if kind=='scalar':
        return p[:,None]
    return np.column_stack((p,np.eye(13)[count].reshape(len(p),39),
                            np.eye(3)[route],reply==-1))


def view(a,kind):
    return features(a['p'],a['count'],a['route'],a['reply'],kind)


def examples(a,kind):
    use = a['a']!=2
    label = a['null'] if kind=='null' else a['code']
    assert np.array_equal(label>=0,use)
    return view(a,kind)[use],(label[use]>0).astype(float),a['p'][use]


def assess(train,valid,k,kind):
    x,y,_ = examples(train,kind)
    w = net.nn.fit(x,y,kind=='shuffled',k+10)
    xv,yv,p = examples(valid,kind)
    alt = net.nn.predict(xv,w)
    gain = (p-yv)**2-(alt-yv)**2
    se = gain.std(ddof=1)/np.sqrt(len(gain))
    w.update(gain=np.array([gain.mean(),se]),adopt=np.array([gain.mean()>2*se]),
             validation=alt)
    return w


def revise(a,w,kind):
    if not w['adopt'][0]:
        return a['p'].copy()
    new = net.nn.predict(view(a,kind),w)
    return np.where(a['a']==2,a['p'],new)


def run(mode):
    actor = load_models()['actor']
    banks = {line:bank(line) for line in TRAIN}
    codec = get_codec(read(B65/'fit_650_first.zip')[1])
    models = load()
    stages = []
    for i,n in enumerate((32768,8192)):
        d,y = stream(i,n,actor,banks,codec)
        seal(f'stream_{i}',d,dict(stage=i,n=n,codec=filehash(B65/'fit_650_first.zip'),
             banks={str(k):v['parent'] for k,v in banks.items()}),mode)
        stages.append((d,y))
    for k in RUNS:
        out = {}
        a,b = [experience(d,y,banks,models[k],k,i) for i,(d,y) in enumerate(stages)]
        record(out,'train',a)
        record(out,'valid',b)
        for kind in VARIANTS:
            record(out,kind,assess(a,b,k,kind))
        seal(f'fit_{k}',out,dict(parent=filehash(B66/f'fit_{k}.zip'),run=k,
              streams=[filehash(STORE/f'stream_{i}.zip') for i in range(2)]),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    run(mode)
