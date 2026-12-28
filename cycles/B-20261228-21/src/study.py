"""Reproducible IPVP cycle 21. Training, frozen interventions and exact replays."""
import hashlib,sys
import numpy as np
from cohort import ROOT,OLD,P,POOL
from world import N,K,S,GROUP,PANELS,training,panel
from neural import effects,fit_effect,fit_reader,fit_chooser,values,infer
sys.path.append(str(OLD/'src'))
from apparatus import read,save,same

RULES=['net','sham','random','singleton','oracle','majority','dissent','rule',
       'scramble','renamed','miswired','one','three','before','mirror']


def path(i):
    return ROOT/f"artifacts/run_{POOL[i]['seed']}.zip"


def sub(a,prefix):
    return {k[len(prefix)+1:]:v for k,v in a.items() if k.startswith(prefix+'_')}


def train(seed):
    a=training(seed,1)
    first,loss1=fit_effect(seed,a['pairs'])
    raw=a['pairs'][:,:,-1]
    avg=np.mean(raw[:,:,0]!=raw[:,:,1])
    b=training(seed,2)
    p=effects(first,b['pairs'])
    w,loss2=fit_reader(seed,p,b['reading'],b['later'])
    c=training(seed,3)
    v,loss3=fit_chooser(seed,effects(first,c['pairs']),c['reading'],c['later'],w)
    out=dict(average=np.array([avg]),effect_loss=loss1,reader_loss=loss2,choice_loss=loss3)
    for prefix,data in [('stage1',a),('stage2',b),('stage3',c),('effect',first),('reader',w),('choice',v)]:
        out.update({prefix+'_'+k:x for k,x in data.items()})
    return out


def argbest(x,lottery):
    return np.where(x==x.max(1,keepdims=True),lottery,-1.).argmax(1)


def vote(x,coin):
    return np.where(x==0,coin[:,None],x>0)


def choose(q,p,lottery,available=None):
    v=values(q,p)
    if available is not None:
        v=np.where(available,v,-np.inf)
    # BLAS may change the last bit after relabelling equivalent arms.
    tied=(v.max(1,keepdims=True)-v)<=1.e-12
    return np.where(tied,lottery,-1.).argmax(1)


def evaluate(d,first,w,q,tape):
    """Network decisions precede any reading of the target or of hidden wiring."""
    p=effects(first,tape)
    lotto=d['lottery']
    ix=np.arange(N)
    choice=choose(q,p,lotto)
    restored=vote(infer(w,p[ix,choice],d['reading'][ix,choice]),d['coin'])
    order=d['order']
    chosen1=order[:,0]
    chosen3=choose(q,p,lotto,(order[:,:3,None]==np.arange(K)).any(1))
    shifted=np.roll(p,1,axis=1)
    bad=choose(q,shifted,lotto)
    newpos=choose(q,shifted,np.roll(lotto,1,axis=1))
    original=(newpos-1)%K
    assert np.array_equal(choice,original)
    # Controls with structural information are kept outside the decision function.
    physical=d['line'][:,None,:]==np.arange(K)[None,:,None]
    size=physical.sum(2)
    oracle=argbest(size,lotto)
    single=argbest(size==1,lotto)
    flips=(tape[...,0]!=tape[...,1])
    group=flips.mean(-1)>=5/6
    heuristic=argbest(group.sum(-1),lotto)
    disagreements=(tape[...,0]!= (tape[...,0].sum(2,keepdims=True)>=3)).mean((1,3))
    critic=argbest(disagreements,d['sensor_lottery'])
    labels=[]
    ports=[]
    def record(action,pred):
        ports.append(action)
        labels.append(pred)
    def trial(action,effect=p,physical_port=None):
        route=action if physical_port is None else physical_port
        reading=d['reading'][ix,route]
        record(action,vote(infer(w,effect[ix,action],reading),d['coin']))
    record(choice,restored)
    trial(choice,physical_port=np.full(N,K))
    trial(lotto.argmax(1))
    trial(single)
    trial(oracle)
    sign=2.*d['reading'][ix,choice]-1
    record(choice,vote(sign.sum(2),d['coin']))
    record(choice,d['reading'][ix,choice,:,critic])
    ballot=(2.*d['reading'][ix,heuristic]-1)*group[ix,heuristic,None,:]
    record(heuristic,vote(ballot.sum(2),d['coin']))
    trial(bad,shifted)
    trial(original)
    trial(choice,physical_port=(choice+1)%K)
    trial(chosen1)
    trial(chosen3)
    record(np.full(N,K),vote(2*d['passive'].sum(1,keepdims=True)-S,d['coin']).repeat(2,1))
    record(choice,restored.copy())  # Evaluator reverses the targets, not the observable bits.
    labels=np.array(labels,dtype=bool)
    ports=np.array(ports,dtype='i1')
    assert labels.shape==(len(RULES),N,2)
    assert np.array_equal(labels[0],labels[9]) and np.array_equal(labels[1,:,0],labels[1,:,1])
    return dict(p=p,utility=values(q,p),ports=ports,answer=labels,critic=critic.astype('i1'))


def run(i,mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    file=path(i)
    if mode=='fit':
        assert not file.exists()
    info=POOL[i]
    seed=info['seed']
    out=train(seed)
    nets=[sub(out,k) for k in ('effect','reader','choice')]
    for key,g in zip(PANELS,GROUP):
        d=panel(seed,g)
        d.update(evaluate(d,*nets,d['tape'][...,:-1,:]))
        out.update({key+'_'+k:v for k,v in d.items()})
        assert np.array_equal(d['tape'][...,0],out['common_tape'][...,0])
        assert np.array_equal(d['passive'],out['common_passive'])
    source=hashlib.sha256((P/'audit/cohort.csv').read_bytes()).hexdigest()
    meta=dict(**info,source=source,panels=PANELS,rules=RULES,stage_offsets=[1,2,3],test=seed+11)
    if mode=='fit':
        save(file,meta,out)
    m,y=read(file)
    assert m==meta
    same(out,y)
    print(i,seed,mode,'OK',source,hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
