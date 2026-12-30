"""Blind adaptation. The law is private to the trial environment."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT.parent/'B-20261230-64'
sys.path.insert(0,str(PREV/'src'))
from train64 import (TRAIN,HOLD,BIND,OP,MODE,SLOT,WIDE,read,save,same,load,nn,net,
                     filehash,natural,load_models,bank,sources,measure,state)
from codec64 import Codec
STORE = ROOT/'artifacts'
RUNS = list(range(650,655))
LAWS = ('same','invert','first','last','noise')
ROUTES = ('keep','read','extend')
PRICE = np.array([0.,.02,.08])
OLD = Codec(load(640),BIND,OP)


def seal(name,d,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,d)
    h,r = read(path)
    assert h==meta
    same(d,r)
    return f'{name} {len(r)} {filehash(path)}'


def sub(d,label):
    return {k[len(label)+2:]:v for k,v in d.items() if k.startswith(label+'__')}


def record(d,label,values):
    d.update({label+'__'+k:v for k,v in values.items()})


def environment_target(law,e,q,s,coin):
    row = np.arange(len(e))
    if law=='noise':
        return coin
    if law in ('same','invert'):
        return state(e,s)[row,q] ^ int(law=='invert')
    hit = BIND[e,q[:,None]]
    pos = hit.argmax(1) if law=='first' else e.shape[1]-1-hit[:,::-1].argmax(1)
    return np.where(hit.any(1),OP[e[row,pos]]==2,s).astype('i1')


class Trials:
    def __init__(self,law,seed,banks,actor):
        self.law,self.seed,self.banks,self.actor = law,seed,banks,actor
        self.log = {}

    def play(self,tag,n,t,index,choose):
        rng = np.random.default_rng([self.seed,655,index])
        e,q = natural(rng,n,t,self.actor)
        s,coin = rng.integers(2,size=(2,n),dtype='i1')
        ids = rng.choice(TRAIN,size=n)
        pairs = sources(rng,self.banks,ids)
        byte = OLD.stream(e)
        a = choose(e,q,s,byte)
        active = environment_target(self.law,e,q,s,coin)
        code,_ = measure(self.banks,ids,pairs,active,a)
        record(self.log,tag,dict(e=e,q=q,s=s,coin=coin,ids=ids,pairs=pairs,byte=byte,a=a,code=code))
        return code>0

    def observe(self,tag,n,t,index):
        def choose(e,q,s,byte):
            return np.random.default_rng([self.seed,656,index]).integers(2,size=n,dtype='i1')
        y = self.play(tag,n,t,index,choose)
        d = sub(self.log,tag)
        view = (d['byte'],d['q'],d['s'],d['a'],y)
        if t<=2:
            x = np.where(BIND[d['e'],d['q'][:,None]],OP[d['e']],3).astype('i1')
            return x,d['s'],d['a'],y.astype(float)
        return view


def features(byte,q,s):
    old = OLD.decode(byte)[np.arange(len(q)),q,s]
    return np.column_stack((np.eye(4)[OLD.unpack(byte)].reshape(len(q),12),
                        np.eye(3)[q],np.eye(2)[s],np.eye(2)[old]))


def refit(model,byte,q,s):
    return net.value(features(byte,q,s),2,model).argmax(1).astype('i1')


def get_codec(d):
    if 'best' in d:
        k,r,_ = d['best']
        return Codec(nn.hard(sub(d,f'k{k}_r{r}')),BIND,OP)


def answers(byte,q,s,reader,codec,extra):
    row = np.arange(len(q))
    options = [OLD.decode(byte)[row,q,s],refit(reader,byte,q,s)]
    if codec is not None:
        options.append(codec.decode(extra)[row,q,s])
    return np.column_stack(options)


def adapt(observe,play,seed):
    data = {}
    byte,q,s,a,y = observe('read',4096,16,0)
    reader = net.estimator(features(byte,q,s),a,y,2,seed+100)
    record(data,'reader',reader)
    byte,q,s,a,y = observe('audit',2048,16,1)
    hits = int(((refit(reader,byte,q,s)==a)==y).sum())
    data['read_hits'] = np.array([hits])
    if hits/len(y)<.90:
        examples = [observe('one',4096,1,2),observe('two',4096,2,3)]
        candidates = []
        for k in (2,3,4,5):
            for r in range(3):
                w = nn.fit(examples,k,[seed,k,r])
                record(data,f'k{k}_r{r}',w)
                candidates.append((k,r,Codec(nn.hard(w),BIND,OP)))
        # Candidates receive the new stream once. Only their summaries survive it.
        scores = []
        action = np.random.default_rng([seed,656,4]).integers(2,size=2048,dtype='i1')
        def check(e,q,s,byte):
            for _,_,codec in candidates:
                scores.append(codec.decode(codec.stream(e))[np.arange(len(q)),q,s])
            return action
        y = play('valid',2048,16,4,check)
        results = [(k,r,int(((v==action)==y).sum())) for (k,r,_),v in zip(candidates,scores)]
        data['results'] = np.array(results)
        data['best'] = np.array(max(results,key=lambda v:v[2]))
    codec = get_codec(data)
    n = 2 if codec is None else 3
    rng = np.random.default_rng([seed,657])
    route = rng.permutation(n*1024)%n
    def select(e,q,s,byte):
        aux = None if codec is None else codec.stream(e)
        return answers(byte,q,s,reader,codec,aux)[np.arange(len(q)),route]
    y = play('route',len(route),32,5,select)
    data['route'] = route.astype('i1')
    for label,hit in [('value',y),('sham',rng.permutation(y))]:
        model = net.estimator(np.ones((len(y),1)),route,hit,n,seed+200)
        record(data,label,model)
        p = net.value(np.ones((1,1)),n,model)[0]
        data[label+'_p'] = p
        data[label+'_choice'] = np.array([(p-PRICE[:n]).argmax()])
    return data


def run(arg):
    seed,mode = arg
    banks = {s:bank(s) for s in TRAIN}
    actor = load_models()['actor']
    logs = []
    for law in LAWS:
        env = Trials(law,seed,banks,actor)
        d = adapt(env.observe,env.play,seed)
        record(d,'trial',env.log)
        logs.append(seal(f'fit_{seed}_{law}',d,dict(seed=seed,law=law,
            parent=filehash(PREV/'artifacts/model_640.zip'),
            actor=filehash(PREV.parent/'B-20261230-61/artifacts/models.zip'),
            binding=filehash(PREV.parent/'B-20261230-62/artifacts/model_620.zip'),
            banks={str(k):b['parent'] for k,b in banks.items()}),mode))
    return '\n'.join(logs)


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    with ProcessPoolExecutor(5) as pool:
        for report in pool.map(run,[(k,sys.argv[1]) for k in RUNS]):
            print(report,flush=True)
