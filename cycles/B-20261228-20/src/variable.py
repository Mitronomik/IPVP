"""20V. Change only the distribution of readout delays during GRU fitting."""
import hashlib,sys
import numpy as np
from model import sequence,init_memory,Adam,mem_grad,memory
from study import ROOT,POOL,read,save,same,path,panel,fit_heads,test,action,apply,respond,summary,BITS
from scipy.special import softmax
from metrics import get,metrics,write,ci

LENGTHS=[0,4,8,16,32]
MODELS=['fixed','variable']
def output(i):
    return ROOT/f"artifacts/variable_{POOL[i]['seed']}.zip"


def train(seed,a):
    rng=np.random.default_rng(seed+2)
    extra=np.random.default_rng(seed+30)
    dist=rng.integers(2,size=(len(a['train_y']),4,4),dtype='i1')
    assert np.array_equal(a['train_dist'],dist)
    seq=sequence(a['train_snap'],dist)
    y=a['train_y']
    p=init_memory(rng)
    opt=Adam()
    history=[]
    length=[]
    for i in range(1600):
        idx=rng.integers(len(y),size=96)
        batch=seq[:,idx].copy()
        batch[2:,:,:4]=rng.choice([-1.,1.],size=batch[2:,:,:4].shape)
        n=extra.integers(9)
        if n>4:
            tail=np.zeros((n-4,len(idx),5))
            tail[:,:,:4]=extra.choice([-1.,1.],size=(n-4,len(idx),4))
            batch=np.concatenate([batch,tail])
        loss,g=mem_grad(p,batch[:n+2],y[idx])
        opt.step(p,g,.007 if i<1300 else .002)
        history.append(loss)
        length.append(n)
    logits,_=memory(p,seq)
    trust,q,loss,digest=fit_heads(seed,a,logits)
    return (p,trust,q),dict(lengths=np.array(length,dtype='i1'),loss=np.array(history),
                            head_losses=loss,feedback_digest=digest)


def run(i,mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    file=output(i)
    if mode=='fit':
        assert not file.exists()
    info=POOL[i]
    seed=info['seed']
    meta,a=read(path(i))
    models=[tuple(get(a,k) for k in ('mem','trust','q'))]
    alt,arrays=train(seed,a)
    models.append(alt)
    for k,module in zip(['mem','trust','q'],alt):
        arrays.update({k+'_'+key:x for key,x in module.items()})
    for j,tag in enumerate(['main','stable']):
        d=panel(seed+31+j,a['parent_weights'],tag)
        rng=np.random.default_rng(seed+33+j)
        tail=rng.integers(2,size=(96,16,4),dtype='i1')
        d['distract']=np.concatenate([d['distract'],np.vstack([tail,tail])],axis=1)
        arrays.update({tag+'_'+key:v for key,v in d.items()})
        cases=[]
        for model in models:
            for n in LENGTHS:
                particular={**d,'distract':d['distract'][:,:n]}
                # Original test reads after four distractors. Move that read to the requested step.
                cases.append(test_delay(particular,*model))
        for key in ('logits','erased','posterior','choices','hint_choices','no'):
            if tag=='stable' and key not in ('logits','posterior','choices'):
                continue
            values=np.stack([r[key] for r in cases])
            if key in ('posterior','choices') and tag=='stable':
                # For stable controls only the network's decision and confidence are used.
                values=values[:,0:1]
            arrays[tag+'_'+key]=values
    m=dict(**info,models=MODELS,lengths=LENGTHS,
           parent_sha256=hashlib.sha256(path(i).read_bytes()).hexdigest())
    if mode=='fit':
        save(file,m,arrays)
    z,y=read(file)
    assert m==z
    same(arrays,y)
    print(i,seed,mode,'OK',m['parent_sha256'],hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)


def test_delay(data,mem,trust,q):
    # Frozen interventions from study.test, with a readout at the end of each variable-length sequence.
    a,b = data['a'],data['b']
    n = len(a)
    ix = np.arange(n)
    cal = summary(data['cal_y'],data['cal_screen'],data['cal_reply'])
    role,ans = data['cal_role'],data['responses']
    seq = sequence(data['snap'],data['distract'])
    logits,state = memory(mem,seq)
    long,_ = memory(mem,seq)
    erased = seq.copy()
    erased[0,:,:4] = 0.
    forget,_ = memory(mem,erased)
    initial,_ = memory(mem,seq[:2])
    prob = softmax(logits,axis=1)
    p = np.clip(prob@BITS,1.e-12,1-1.e-12)
    factor = np.log(p)@BITS.T+np.log1p(-p)@(1-BITS).T
    pick,gain = action(q,logits,cal)
    # Explicit same-cost reference probes with identical opt-outs.
    independent = (role==0).argmax(1)
    copy = (role==1).argmax(1)
    repeat = np.where(pick==16,16,4*(pick//4)+copy)
    optimal = np.where((a!=b).any(1),4*(a!=b).argmax(1)+independent,16)
    heuristic = 4*abs(p-.5).argmin(1) + cal[:,:,0].argmax(1)
    bad = np.roll(cal,1,axis=1)
    shuffle,_ = action(q,logits,bad)
    trap = np.where((role==0)[:,None,None,:],b[:,None,:,None],ans)
    relabel,_ = action(q,logits,bad)
    assert np.array_equal(relabel,shuffle)
    renamed = np.where(relabel==16,16,4*(relabel//4)+(relabel-1)%4)
    empty = np.full(n,16)
    streams = [(pick,cal,ans),(repeat,cal,ans),(data['random'],cal,ans),
               (optimal,cal,ans),(heuristic,cal,ans),(shuffle,bad,ans),
               (pick,cal,trap),(renamed,cal,ans),(empty,cal,ans),(pick,cal,ans)]
    posterior = np.stack([apply(trust,factor if j==9 else logits,c,d,r)
                          for j,(c,d,r) in enumerate(streams)])
    choices = np.stack([c for c,d,r in streams])
    # Historical interventions precede any paid choice.
    cal_no = np.where((role==0)[:,:,None],cal[ix,copy,None,:],cal)
    no,_ = action(q,logits,cal_no)
    hint_outputs = []
    hint_choices = []
    for method,bit in [(independent,data['hint']),(copy,np.repeat(b[ix,data['hint_obj'],None],2,axis=1))]:
        pre = respond(trust,np.repeat(logits,2,axis=0),np.repeat(cal[ix,method],2,axis=0),
                      np.repeat(data['hint_obj'],2),bit.ravel())
        chosen,_ = action(q,pre,np.repeat(cal,2,axis=0))
        hint_outputs.append(pre.reshape(n,2,16))
        hint_choices.append(chosen.reshape(n,2))
    assert np.array_equal(posterior[1,:,0],posterior[1,:,1])
    assert np.array_equal(posterior[6,:,0],posterior[6,:,1])
    assert np.array_equal(posterior[8,:,0],posterior[8,:,1])
    # These are predictions, rounded only for storage.
    result=dict(logits=logits.astype('f4'),state=state.astype('f4'),long=long.astype('f4'),
                erased=forget.astype('f4'),initial=initial.astype('f4'),
                gain=gain.astype('f4'),choices=choices.astype('i1'),no=no.astype('i1'),
                hint_logits=np.array(hint_outputs,dtype='f4'),hint_choices=np.array(hint_choices,dtype='i1'),
                posterior=posterior.astype('f4'))
    if len(seq)==6:
        same(result,test(data,mem,trust,q))
    return result


def view(a,k):
    result={}
    for tag in ['main','stable']:
        items=get(a,tag)
        for key,v in items.items():
            if key in ['logits','posterior','choices','hint_choices','no','erased']:
                v=v[k]
            result[tag+'_'+key]=v
    return result


def derive(root):
    scores,flags,summary,delta=[],[],[],[]
    for i,info in enumerate(POOL):
        m,a=read(output(i))
        for k in range(10):
            key=dict(group=info['group']+info['origin'],seed=info['seed'],
                     model=MODELS[k//5],steps=LENGTHS[k%5])
            s,f=metrics(view(a,k))
            scores.append(dict(**key,**s))
            flags.append(dict(**key,**f))
    for group in ('main16','main16F','pilot16','pilot16F'):
        mask=lambda rows,name,n:[r for r in rows if r['group']==group and r['model']==name and r['steps']==n]
        for n in LENGTHS:
            for label in MODELS:
                part=mask(scores,label,n)
                checks=mask(flags,label,n)
                key=dict(group=group,steps=n,model=label)
                values={k:np.mean([r[k] for r in part]) for k in ['two','quartets','probe','accuracy','buy_stable','other']}
                counts={k:sum(r[k] for r in checks) for k in ['need','memory','check','complete']}
                summary.append(dict(**key,**values,**counts))
            for metric in ['two','probe','accuracy']:
                x,y=[mask(scores,name,n) for name in MODELS]
                diff=[b[metric]-a[metric] for a,b in zip(x,y)]
                delta.append(dict(group=group,steps=n,metric=metric,**ci(diff)))
    joint=[]
    for info in POOL:
        for label in MODELS:
            ok=[r['complete'] for r in flags if r['seed']==info['seed'] and r['model']==label]
            assert len(ok)==5
            joint.append(dict(group=info['group']+info['origin'],seed=info['seed'],model=label,
                              train_range=int(all(ok[:3])),all_five=int(all(ok))))
    for name,rows in [('variable',scores),('variable_flags',flags),('variable_means',summary),
                      ('variable_delta',delta),('variable_joint',joint)]:
        write(root/(name+'.csv'),rows)

if __name__=='__main__':
    if sys.argv[1]=='tables':
        from pathlib import Path
        derive(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
    else:
        run(int(sys.argv[1]),sys.argv[2])
