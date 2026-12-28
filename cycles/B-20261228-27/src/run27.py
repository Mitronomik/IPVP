"""Replay 26R, then give a second controller the right to veto and to compose probes."""
import sys
import hashlib
import numpy as np
from cohort27 import HERE,ROWS,archive,digest
from world import panel,feedback,states,examine,steps,success,TEST,draw,read,save,same,output
from realized import choose,apply,extract
from learn27 import train,counts,action_values,SAFE,PRICE,NONE,WAIT,EDIT,BYPASS

MODES = ('I+','W+','I-','W-','N')
ARMS = ('active','old','wait','random','one','rotate','swap','oracle','rule','noise','hidden')
K = 5

def file(r):
    return HERE/f"artifacts/probe_{r['seed']}.zip"

def setup(seed,a,b,old):
    d = panel(seed,a,b)
    hist,offers = feedback(d)
    n = len(d['fault'])
    k = np.arange(n)*4
    # In W both old routes now have the same external sign reversal.
    offers[k+1,:,1] = offers[k+1,:,0]
    h = hist.mean(-1)
    actor = extract(old,'editor')
    p,_ = choose(actor,extract(old,'selector'),h)
    loc,_,_ = apply(actor,h,p,offers.mean(-1))
    assert np.array_equal(hist[k],hist[k+1]) and np.array_equal(offers[k],offers[k+1])
    assert np.array_equal(p[k],p[k+1]) and np.array_equal(loc[k],loc[k+1])
    old_rows = (k[:,None]+np.array([0,1,0,1,3])).ravel()
    rng = np.random.default_rng(seed+1)
    key = rng.integers(K,size=(n,2),dtype='i1')
    missing = rng.integers(2,size=n,dtype='i1')
    test = draw(rng,(n,5,5),TEST)
    step = steps(a,b,test['amp'],test['noise'],np.arange(5)[None,:,None])
    d.update(code=a,decoder=b,history=hist[old_rows],offers=offers[old_rows],
             legacy_plan=p[old_rows],candidate=loc[old_rows],key=key,missing=missing,
             pulse_noise=rng.integers(10,size=(n,2,K,7),dtype='i1'),
             probe_amp=test['amp'],probe_noise=test['noise'],probe_step=step,
             probe_draw=rng.integers(10,size=(n,5,5),dtype='i1'),
             lottery=rng.integers(K*K,size=n,dtype='i1'))
    pre,_ = states(b,d,np.full(4*n,5))
    d['pre'] = pre[old_rows]
    return d

def layout(d):
    i = np.arange(len(d['candidate']))
    keys = d['key'][i//5].copy()
    blocked = np.isin(i%5,[2,3])
    keys[i[blocked],d['missing'][i[blocked]//5]] = -1
    return keys

def pairs(trace):
    # Every ordering is legal. The selector only sees two pulse counts per action.
    x = counts(trace)
    return np.stack((np.repeat(x[:,0],K,1),np.tile(x[:,1],(1,K))),axis=-1)

def run_arm(d,actor,selector,prior,arm):
    n = len(d['candidate'])
    i = np.arange(n)
    group,mode = i//5,i%5
    keys = layout(d)
    slot = d['candidate']
    alert = slot<5
    level = 2 if arm=='noise' else 1
    trace = (keys[:,:,None]!=np.arange(K))[:,:,:,None] ^ (d['pulse_noise'][group]<level)
    if arm=='one':
        trace[:,1] = d['pulse_noise'][group,1]>=level
    if arm=='rotate':
        trace = np.roll(trace,1,axis=2)
    x = pairs(trace)
    values = output(selector,x.reshape(-1,2)).reshape(n,K*K)-PRICE
    plan = values.argmax(1)
    query = alert & (values[i,plan]>max(SAFE,prior))
    if arm=='random':
        plan = d['lottery'][group].astype(int)
    if arm=='oracle':
        plan = np.where((keys>=0).all(1),keys[:,0]*K+keys[:,1],plan)
    if arm=='rule':
        best = trace.sum(-1).argmin(2)
        plan = best[:,0]*K+best[:,1]
        query = alert & (trace.sum(-1).min(2)<=2).all(1)
    if arm in ('old','wait'):
        query[:] = False
    # The one-bank control visibly lacks the second switch. Hidden leaves calibration intact.
    linked = (plan//K!=keys[:,0]) | (plan%K!=keys[:,1])
    if arm in ('hidden','one'):
        linked[:] = True
    target = np.minimum(slot,4)
    hit = target==d['fault'][group]
    reverse = hit & (np.isin(mode,[0,2]) | (np.isin(mode,[1,3]) & linked))
    amp = d['probe_amp'][group,target]
    step = d['probe_step'][group,target]
    response = (~success(amp,step,reverse[:,None])) ^ (d['probe_draw'][group,target]<level)
    if arm=='swap':
        for k in (0,2):
            left = i[k::5]
            response[left],response[left+1] = response[left+1].copy(),response[left].copy()
    # Only requested observations enter the downstream model.
    action = np.where(alert,EDIT if prior>SAFE else WAIT,NONE).astype('i1')
    if arm=='old':
        action[alert] = EDIT
    if arm=='wait':
        action[alert] = WAIT
    choice = action_values(actor,x[query,plan[query]],counts(response[query]))
    action[query] = 1+choice.argmax(1)
    if arm=='rule':
        action[query] = np.where(response[query].sum(1)>=3,EDIT,BYPASS)
        action[alert&~query] = WAIT
    if arm=='active':
        v = np.zeros((n,3))
        v[query] = choice
        d.update(trace=trace,values=values,decision_values=v)
    d[arm+'_plan'] = np.where(query,plan,-1).astype('i1')
    d[arm+'_action'] = action
    d[arm+'_answer'] = np.where(query,np.packbits(response,axis=1)[:,0],0).astype('u1')
    d[arm+'_free'] = query&~linked
    assert np.array_equal(action[2::5],action[3::5])
    if arm in ('hidden','one'):
        assert np.array_equal(action[0::5],action[1::5])

def evaluate(d):
    n = len(d['fault'])
    b = d['decoder']
    k = np.arange(n*5)
    slot = d['candidate']
    post = d['pre'].copy()
    edit = d['active_action']==EDIT
    post[k[edit],:,slot[edit]] *= -1
    d['post'] = post
    # Reuse the 26 matrix evaluator in five homogeneous blocks of four duplicates.
    for tag in ('pre','post'):
        moves = []
        for m in range(5):
            mat = np.repeat(d[tag][m::5],4,axis=0)
            st,_,_ = examine(d['code'],b,d,mat)
            moves.append(st[::4])
        d[tag+'_future'] = np.stack(moves,1).reshape(n*5,5,32)
    f = d['fault'][k//5]
    step = d['post_future'][k,f]
    # External faults persist on ordinary paths. A repaired decoder is evaluated
    # on transfer. For bypass, evaluate actual remaining linkage.
    reverse = np.isin(k%5,[1,3]) & (d['active_action']==BYPASS) & ~d['active_free']
    ok = success(d['amp'][k//5,f,9:],step,reverse[:,None])
    d['transfer'] = np.packbits(ok,axis=1)

def run(row,op):
    meta,old = read(archive(row))
    assert meta['seed']==row['parent']
    seed = row['seed']
    a,b = old['code'],old['decoder']
    actor,selector,prior,log = train(seed,a,b)
    d = setup(seed+150,a,b,old)
    for arm in ARMS:
        run_arm(d,actor,selector,prior,arm)
    evaluate(d)
    d.update(log)
    h = hashlib.sha256()
    for model in (actor,selector):
        for _,w in sorted(model.items()):
            h.update(w.tobytes())
    info = dict(row,weights=h.hexdigest(),parent_sha=digest(archive(row)),schema=1)
    path = file(row)
    if op=='fit':
        save(path,info,d)
    persisted,data = read(path)
    assert persisted==info
    same(d,data)
    print(seed,op,'OK',info['weights'],digest(path),flush=True)

if __name__=='__main__':
    assert sys.argv[1] in ('fit','verify')
    run(ROWS[int(sys.argv[2])],sys.argv[1])
