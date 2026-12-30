"""Recompute forecasts, budgets and paired outcomes without the deployment loop."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train72 import (np,B71,CUTS,view,resources,ROOT,B70,B69,STORE,HOLD,LAWS,T,SIZE,CAP,RUNS,read,sub,
                     HISTORY,filehash)
from train71 import COPIES,decode
from decide72 import B65,SCENES,CASES,M,bank,load,candidates
from train69 import TRAIN
sys.path.insert(0,str(B65.parent/'tests'))
from check65 import independent,response
eq = np.testing.assert_array_equal


def weights(k):
    h,w = read(STORE/f'fit_{k}.zip')
    assert set(h['train'])==set(RUNS)-{k} and h['held']==k
    eq(h['parents'],[filehash(B71/f'train_{i}.zip') for i in h['train']])
    models = []
    hints = []
    for tag in HISTORY:
        _,a = read(B70/f'fit_{k}_{tag}.zip')
        if not models:
            models.append(decode(sub(a,'old'))[1:])
        models.append(decode(sub(a,COPIES[a['choice'][0]]))[1:])
        rate = np.array([a['y'][a['x']==x].mean() for x in (0,1)])
        c = a['y']-rate[a['x'],None]
        hints.append((c[:,:-1]*c[:,1:]).mean())
    assert h['base']==filehash(B71/f'fit_{k}.zip')
    _,old = read(B71/f'fit_{k}.zip')
    for key in ('a','b','c','d'):
        eq(old['probe__'+key],w['probe__'+key])
        eq(old['review__'+key],w['prior__'+key])
    return w,sub(w,'probe'),models,np.mean(hints),rate


def mlp(w,f):
    return w['d']+np.tanh(w['b']+f@w['a'])@w['c']


def actions(d,run):
    w,probe,models,flat,rate = run
    eq(d['rate'],rate)
    # Reconstruct every candidate filter in parallel, irrespective of purchases.
    shape = d['when'].shape
    ident,token,episode = np.indices(shape).reshape(3,-1)
    n = len(ident)
    seen = d['seen'].reshape(n,T)
    when = d['when'].ravel()
    assert ((when>=-1)&(when<T)).all()
    history = np.array([SCENES[s][1] for s,p in CASES])[ident]
    policy = np.array([p for s,p in CASES])[ident]
    scenes = np.array([s for s,p in CASES])[ident]
    t0,a,b = np.stack([r[token] for r,e in models]).T
    e = np.stack([e for r,e in models])
    belief = np.stack([1-t0,t0],axis=2)
    transition = np.stack([1-a,a,1-b,b],axis=2).reshape(n,3,2,2)
    for t in range(T):
        hint = np.where(scenes=='flat',flat,d['hints'][episode,t,(t<history).astype(int)])
        mass = belief*e
        q = mass.sum(2)
        positive = (mass*e).sum(2)/q
        negative = ((belief-mass)*e).sum(2)/(1-q)
        def snapshot(used):
            m = np.where(used,1+(when<history),0)
            ix = (np.arange(n),m)
            free = 8-2*used-(seen[:,:t]>=0).sum(1)
            f = np.stack([2*token-1,20*hint,5*(q[ix]-.75),5*(positive[ix]-q[ix]),
                          5*(q[ix]-negative[ix]),free/8,np.full(n,1-t/8)],axis=1)
            return f,free,np.stack([q[ix],positive[ix],negative[ix]],axis=1)
        past = (when>=0)&(when<t)
        f,free,_ = snapshot(past)
        now,wait = mlp(sub(w,'step'+str(t)),f).T*SIZE
        if t==7:
            wait[:] = 0.
        agent = (now>0)&(now>wait)
        purchase = np.select([policy==s for s in ('agent','skip','first','fifth','mask','cut','prior')],
                     [agent,agent&(t>0),t==0,t==4,now>0,now>w['cut'][0],
                      mlp(sub(w,'prior'),f).ravel()>0],default=False)
        eq(when==t,purchase&~past&(free>=2))
        f,free,probs = snapshot(past|(when==t))
        pay = mlp(probe,f)
        score = (pay*(probs[:,1:]>=.75)).sum(1)-pay.sum(1)*(probs[:,0]>=.75)-.25/16
        req = (score>0)&(free>2*((policy=='fifth')&(t<4)))
        eq(req,seen[:,t]>=0)
        eq(d['give'][...,t].ravel(),probs[np.arange(n),np.where(req,2-seen[:,t],0)]>=.75)
        actual = np.stack([now,wait,score],axis=1)[policy=='agent'].reshape(-1,2,M,3)
        np.testing.assert_allclose(actual,d['values'][...,t,:],atol=2.e-6)
        post = np.where(req[:,None,None],np.where(seen[:,t,None,None]==1,mass,belief-mass),belief)
        post /= post.sum(2,keepdims=True)
        belief = (post[:,:,:,None]*transition).sum(2)
    for s1,s2,limit in [('late','none',4),('late','false',4),('stale','none',4)]:
        i,j = [CASES.index((s,'agent')) for s in (s1,s2)]
        for field in ('seen','give'):
            eq(d[field][i,...,:limit],d[field][j,...,:limit])
        for r in range(limit+int(s1=='late' and s2=='false')):
            eq(d['when'][i]==r,d['when'][j]==r)


def check():
    assert not set(TRAIN)&set(HOLD)
    models = load()
    plans = {k:weights(k) for k in RUNS}
    for k in RUNS:
        check_wait(k,plans[k][0])
    files,raw = read(STORE/'outcomes.zip')
    lines = pd.read_csv(ROOT/'results'/'lines.csv').set_index(['run','law','line','token','scene','policy'])
    total = 0
    for line in HOLD:
        b = bank(line)
        for law in LAWS:
            path = STORE/f'choices_{line}_{law}.zip'
            assert files[path.stem]==filehash(path)
            h,out = read(path)
            eq(h['fits'],[filehash(STORE/f'fit_{k}.zip') for k in RUNS])
            eq(h['cases'],CASES)
            truth = sub(raw,f'{line}_{law}')
            env = sub(out,'pool')
            y = independent(env['e'])[law][np.arange(2048),env['q'],env['s']].astype(int)
            eq(y,np.concatenate([out['audit_active'],truth['active']]))
            for folder in (B69,B70,B71):
                _,prev = read(folder/path.name)
                assert not set(map(bytes,env['e']))&set(map(bytes,prev['pool__e']))
            assert not set(map(bytes,env['e'][:1024]))&set(map(bytes,env['e'][1024:]))
            codes = np.concatenate([out['audit_code'],truth['code']])
            for i,pair in enumerate(env['pairs']):
                eq([[response(b['weights'][v],b['tests'][p]) for p in pair] for v in pair],codes[i])
            for k in RUNS:
                d = sub(out,str(k))
                ix,answer = candidates(env,1-(12-env['counts'])/6,models[k],k)
                eq(ix,d['eligible'])
                eq(answer,d['a'])
                assert (d['audit']<1024).all() and (d['future']>=1024).all()
                for key in ('audit','future'):
                    assert np.isin(d[key],ix).all()
                    assert all(len(np.unique(row))==row.size for row in d[key])
                actions(d,plans[k])
                for tok in (0,1):
                    for r,(scene,policy) in enumerate(CASES):
                        on = np.arange(T)>=SCENES[scene][0]
                        def success(pool,coin,uniform,state,active):
                            v = np.where(state,y[pool],coin)
                            return np.where(active,v==answer[pool],uniform<d['rate'][tok])
                        measured = success(d['audit'],out['coin'],out['uniform'],out['state'][tok],on)
                        hit = success(d['future'],truth['coin'],truth['uniform'],out['state'][tok,:,:,None],on[:,None])
                        ask = d['seen'][r,tok]>=0
                        eq(d['seen'][r,tok],np.where(ask,measured,-1))
                        paid = d['when'][r,tok]>=0
                        cost = ask.sum(1)+2*paid
                        assert (cost<=8).all()
                        given = d['give'][r,tok,:,:,None]
                        net = (np.where(hit,1,-3)*given).sum()-.25*cost.sum()
                        ref = lines.loc[(k,law,line,tok,scene,policy)]
                        assert ref.net==net and ref.errors==(given&~hit).sum()
                        assert ref.reviews==paid.sum() and ref.probes==ask.sum()
                        assert ref.maximum==cost.max() and ref.spend==cost.sum()
                        total += hit.size
    print('OK. Held-out controllers, parent hashes, fresh histories and separated pools.')
    print('OK. Independent physical outcomes, filter bank, review timing, probes, claims and matched prefixes.')
    print('OK. Utility, errors and resource limits for',len(lines),'cells and',total,'decisions incl. controls.')


def check_wait(k,w):
    # Reconstruct the option target using only predictions from later steps.
    # No maximisation over realised future returns is allowed.
    ids = [i for i in RUNS if i!=k]
    tapes = [read(B71/f'train_{i}.zip')[1] for i in ids]
    now = w['now']/4
    option = np.zeros(len(now))
    estimate = np.zeros_like(now)
    for t in reversed(range(T)):
        eq(w['wait'][:,t]/4,option)
        inputs = []
        for i,d,past,valid in zip(ids,tapes,np.split(w['prefix'],4),np.split(w['valid'],4)):
            x = d['x']
            left = CAP-(past[:,:t]>=0).sum(1)
            eq(left>=2,valid[:,t])
            eq(np.where(past[:,t]>=0,d['probe'][:,t],-1),past[:,t])
            inputs.append(view(resources(i),x,np.zeros(len(x),int),t,past,d['hint'][:,t],left)[0])
        score,wait = mlp(sub(w,'step'+str(t)),np.vstack(inputs)).T*SIZE
        estimate[:,t] = score
        if t==7:
            wait[:] = 0
        use = (score>0)&(score>wait)&w['valid'][:,t]
        option[use] = now[use,t]
    # Independently sum first eligible crossings at every threshold.
    totals = []
    for c in CUTS:
        event = w['valid']&(estimate>c)
        totals.append(now[event&(np.cumsum(event,axis=1)==1)].sum())
    eq(totals,w['totals'])
    assert CUTS[np.argmax(totals)]==w['cut'][0]
    print('OK. Continuation targets and threshold',k,w['cut'][0],flush=True)


if __name__=='__main__':
    check()
