"""IPVP 20. Fit and fully replay all three neural modules and the blind tests."""
import hashlib,io,sys,zipfile
import numpy as np
from scipy.special import softmax,expit
from cohort import ROOT,P,POOL
from model import (BITS,PRICE,encode,sequence,memory,fit_memory,small,Adam,grad_head,
                   evaluate,action,respond)
from worlds import bank,panel,calibration,summary,answers
from apparatus import read,save,same

TAGS=['main','stable','transfer']
MODES=['net','repeat','random','oracle','heuristic','scramble','trap','renamed','none','factor']
def path(i):
    return ROOT/f"artifacts/run_{POOL[i]['seed']}.zip"


def feedback(rng,data,prior):
    # Every training interaction follows an exploratory random probe, with one realized outcome.
    n = 192
    ids = rng.integers(len(prior),size=n)
    y = BITS[data['train_y'][ids]]
    screen = data['train_b'][ids]
    truth,shown,role,replies = calibration(rng,n)
    k = rng.integers(4,size=n)
    j = rng.integers(4,size=n)
    ix = np.arange(n)
    cal = summary(truth,shown,replies)[ix,k]
    bit = answers(rng,y[:,None,:],screen,role)[ix,0,j,k]
    return prior[ids,j],cal,bit,y[ix,j]


def fit_heads(seed,data,logits):
    prior = np.clip(softmax(logits,axis=1)@BITS,1.e-10,1-1.e-10)
    fitted,losses = [],[]
    digest = hashlib.sha256()
    for stage in range(2):
        rng = np.random.default_rng(seed+3+stage)
        net = small(rng,2+stage)
        opt = Adam()
        trace = []
        for i in range(1000):
            p,cal,obs,y = feedback(rng,data,prior)
            for x in (p,cal,obs,y):
                digest.update(x.tobytes())
            before = np.log(p/(1-p))
            sign = 2.*obs-1
            if stage==0:
                x = cal
                z = before+sign*evaluate(net,x)
                # Equivalent gradient to final complete-world log loss under the structured update.
                d = sign*(expit(z)-y)
                loss = np.logaddexp(0,z)-y*z
            else:
                x = np.column_stack([2*p-1,cal])
                z = before+sign*evaluate(fitted[0],cal)
                realized = (np.logaddexp(0,before)-y*before)-(np.logaddexp(0,z)-y*z)
                d = evaluate(net,x)-realized
                loss = .5*d*d
            opt.step(net,grad_head(net,x,d/len(p)),.012 if i<800 else .003)
            trace.append(loss.mean())
        fitted.append(net)
        losses.append(trace)
    return *fitted,np.array(losses),np.frombuffer(digest.digest(),dtype='u1')


def fit(seed,parent):
    a = bank(seed,parent)
    rng = np.random.default_rng(seed+2)
    dist = rng.integers(2,size=(len(a['train_y']),4,4),dtype='i1')
    seq = sequence(a['train_snap'],dist)
    mem,loss = fit_memory(rng,seq,a['train_y'])
    logits,_ = memory(mem,seq)
    trust,q,aux,digest = fit_heads(seed,a,logits)
    a.update(train_dist=dist,memory_loss=loss,head_losses=aux,feedback_digest=digest)
    for name,p in [('mem',mem),('trust',trust),('q',q)]:
        a.update({name+'_'+k:v for k,v in p.items()})
    return a,mem,trust,q


def apply(trust,prior,choice,cal,ans):
    n = len(prior)
    ix = np.arange(n)
    j,k = (choice%16)//4,choice%4
    bit = ans[ix,:,j,k]
    which = cal[ix,k]
    out = respond(trust,np.repeat(prior,2,axis=0),np.repeat(which,2,axis=0),
                  np.repeat(j,2),bit.ravel()).reshape(n,2,16)
    return np.where((choice==16)[:,None,None],prior[:,None,:],out)


def test(data,mem,trust,q):
    a,b = data['a'],data['b']
    n = len(a)
    ix = np.arange(n)
    cal = summary(data['cal_y'],data['cal_screen'],data['cal_reply'])
    role,ans = data['cal_role'],data['responses']
    seq = sequence(data['snap'],data['distract'])
    logits,state = memory(mem,seq[:6])
    long,_ = memory(mem,seq)
    erased = seq[:6].copy()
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
    return dict(logits=logits.astype('f4'),state=state.astype('f4'),long=long.astype('f4'),
                erased=forget.astype('f4'),initial=initial.astype('f4'),
                gain=gain.astype('f4'),choices=choices.astype('i1'),no=no.astype('i1'),
                hint_logits=np.array(hint_outputs,dtype='f4'),hint_choices=np.array(hint_choices,dtype='i1'),
                posterior=posterior.astype('f4'))


def run(i,mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    file = path(i)
    if mode=='fit':
        assert not file.exists()
    info = POOL[i]
    seed = info['seed']
    src = P/f"artifacts/rare_{info['parent']}.zip"
    with zipfile.ZipFile(src) as z:
        parent = np.load(io.BytesIO(z.read('weights.npy')),allow_pickle=False)
    assert parent.shape==(34,)
    meta = dict(**info,parent_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                modes=MODES,panels=TAGS,price=PRICE,seeds=[seed+x for x in [1,2,3,4,11,12,13]])
    a,mem,trust,q = fit(seed,parent)
    a.update(parent_weights=parent)
    for j,tag in enumerate(TAGS):
        d = panel(seed+11+j,parent,tag)
        d.update(test(d,mem,trust,q))
        a.update({tag+'_'+key:v for key,v in d.items()})
    if mode=='fit':
        save(file,meta,a)
    m,y = read(file)
    assert m==meta
    same(a,y)
    print(i,seed,mode,'OK',meta['parent_sha256'],hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
