"""Recompute forecasts, budgets and paired outcomes without the deployment loop."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train73 import (np,B72,B71,view,resources,ROOT,B70,B69,STORE,HOLD,LAWS,T,SIZE,CAP,RUNS,read,sub,
                     HISTORY,filehash)
from train71 import COPIES,decode
from decide73 import HORIZONS,POLICIES, B65,SCENES,M,bank,load,candidates
from layout73 import CASES,DECLARED
from train69 import TRAIN
sys.path.insert(0,str(B65.parent/'tests'))
from check65 import independent,response
eq = np.testing.assert_array_equal


def weights(k):
    meta,net = read(STORE/f'fit_{k}.zip')
    path = B72/f'fit_{k}.zip'
    assert meta['base']==filehash(path)
    h,w = read(path)
    for name in ('held','parents','train'):
        eq(h[name],meta[name])
    check_effect(w,net,h['train'])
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
    return w,net,sub(w,'probe'),models,rate


def mlp(w,f):
    return w['d']+np.tanh(w['b']+f@w['a'])@w['c']


def actions(d,run,horizon):
    w,net,probe,models,rate = run
    eq(d['rate'],rate)
    # Reconstruct every candidate filter in parallel, irrespective of purchases.
    rows = [r for r,(h,s,p) in enumerate(CASES) if h==horizon]
    traces = [j for j,(h,s) in enumerate([a[:2] for a in CASES if a[2]=='agent']) if h==horizon]
    cases = [CASES[r] for r in rows]
    shape = d['when'][rows].shape
    ident,token,episode = np.indices(shape).reshape(3,-1)
    n = len(ident)
    seen = d['seen'][rows].reshape(n,T)
    when = d['when'][rows].ravel()
    assert ((when>=-1)&(when<horizon)).all()
    history = np.array([SCENES[h,s][1] for h,s,p in cases])[ident]
    policy = np.array([p for h,s,p in cases])[ident]
    assert (seen[:,horizon:]==-1).all() and not d['give'][rows,...,horizon:].any()
    t0,a,b = np.stack([r[token] for r,e in models]).T
    e = np.stack([e for r,e in models])
    belief = np.stack([1-t0,t0],axis=2)
    transition = np.stack([1-a,a,1-b,b],axis=2).reshape(n,3,2,2)
    for t in range(horizon):
        hint = d['hints'][episode,t,(t<history).astype(int)]
        mass = belief*e
        q = mass.sum(2)
        positive = (mass*e).sum(2)/q
        negative = ((belief-mass)*e).sum(2)/(1-q)
        def snapshot(used):
            m = np.where(used,1+(when<history),0)
            ix = (np.arange(n),m)
            free = 8-2*used-(seen[:,:t]>=0).sum(1)
            f = np.stack([2*token-1,20*hint,5*(q[ix]-.75),5*(positive[ix]-q[ix]),
                          5*(q[ix]-negative[ix]),free/8,np.full(n,(horizon-t)/8)],axis=1)
            return f,free,np.stack([q[ix],positive[ix],negative[ix]],axis=1)
        past = (when>=0)&(when<t)
        f,free,_ = snapshot(past)
        now,wait = mlp(sub(w,'step'+str(T-horizon+t)),f).T*SIZE
        if t==horizon-1:
            wait[:] = 0.
        agent = (now>0)&(now>wait)
        prob = sigmoid(sub(net,'agent'),f)
        shuffled = sigmoid(sub(net,'shuffle'),f)
        purchase = np.select([policy==s for s in ('agent','old','cut','raw','shuffle','forced')],
                     [agent&(prob>net['agent__cut'][0]),agent,now>w['cut'][0],
                      agent&(hint>net['raw__cut'][0]),agent&(shuffled>net['shuffle__cut'][0]),
                      t==horizon-1],default=False)
        eq(when==t,purchase&~past&(free>=2))
        f,free,probs = snapshot(past|(when==t))
        pay = mlp(probe,f)
        score = (pay*(probs[:,1:]>=.75)).sum(1)-pay.sum(1)*(probs[:,0]>=.75)-.25/16
        req = (score>0)&(free>2*((policy=='forced')&(t<horizon-1)))
        eq(req,seen[:,t]>=0)
        eq(d['give'][rows,...,t].ravel(),probs[np.arange(n),np.where(req,2-seen[:,t],0)]>=.75)
        actual = prob[policy=='agent'].reshape(-1,2,M)
        np.testing.assert_allclose(actual,d['prob'][traces,...,t],atol=2.e-6)
        post = np.where(req[:,None,None],np.where(seen[:,t,None,None]==1,mass,belief-mass),belief)
        post /= post.sum(2,keepdims=True)
        belief = (post[:,:,:,None]*transition).sum(2)
    for policy in POLICIES:
        i,j = [CASES.index((horizon,s,policy)) for s in ('final','none')]
        for field in ('seen','give'):
            eq(d[field][i,...,:horizon-1],d[field][j,...,:horizon-1])
        for t in range(horizon-1):
            eq(d['when'][i]==t,d['when'][j]==t)
    if horizon==8:
        for a,b in [('final','false'),('none','hidden')]:
            i,j = [CASES.index((8,s,'agent')) for s in (a,b)]
            eq(d['when'][i],d['when'][j])


def check():
    assert not set(TRAIN)&set(HOLD)
    models = load()
    plans = {k:weights(k) for k in RUNS}
    files,raw = read(STORE/'outcomes.zip')
    lines = pd.read_csv(ROOT/'results'/'lines.csv').set_index(['run','law','line','token','horizon','scene','policy'])
    total = 0
    for line in HOLD:
        b = bank(line)
        for law in LAWS:
            path = STORE/f'choices_{line}_{law}.zip'
            assert files[path.stem]==filehash(path)
            h,out = read(path)
            eq(h['fits'],[filehash(STORE/f'fit_{k}.zip') for k in RUNS])
            eq(h['cases'],DECLARED)
            truth = sub(raw,f'{line}_{law}')
            env = sub(out,'pool')
            y = independent(env['e'])[law][np.arange(2048),env['q'],env['s']].astype(int)
            eq(y,np.concatenate([out['audit_active'],truth['active']]))
            for folder in (B69,B70,B71,B72):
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
                for h in HORIZONS:
                    actions(d,plans[k],h)
                for tok in (0,1):
                    for r,(h,scene,policy) in enumerate(CASES):
                        on = np.arange(T)>=SCENES[h,scene][0]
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
                        ref = lines.loc[(k,law,line,tok,h,scene,policy)]
                        assert ref.net==net and ref.errors==(given&~hit).sum()
                        assert ref.reviews==paid.sum() and ref.probes==ask.sum()
                        assert ref.maximum==cost.max() and ref.spend==cost.sum()
                        when = d['when'][r,tok]
                        actual_change = np.array([not np.array_equal(plans[k][3][i][1],plans[k][3][0][1])
                                                  for i in (0,1,2)])
                        changed = actual_change[np.where(paid,1+(when<SCENES[h,scene][1]),0)]
                        success = changed&(when==h-1)&ask[:,h-1]
                        assert ref.changed==changed.sum() and ref.success==success.sum()
                        if scene=='final':
                            null = CASES.index((h,'none',policy))
                            assert ref.paired==(success&(d['when'][null,tok]==-1)).sum()
                        total += hit[:,:h].size
    print('OK. Held-out controllers, parent hashes, fresh histories and separated pools.')
    print('OK. Independent physical outcomes, filter bank, review timing, probes, claims and matched prefixes.')
    print('OK. Utility, errors and resource limits for',len(lines),'cells and',total,'decisions incl. controls.')


def sigmoid(w,x):
    return 1/(1+np.exp(-mlp(w,x[...,:6])[...,0]))


def check_effect(w,net,ids):
    eq(net['effect'],w['now']/4+.5!=0)
    eq(net['train'],np.arange(len(w['now']))%8192<6144)
    eq(net['eligible'],net['train'][:,None]&w['valid'])
    inputs = []
    for i,labels,shuffled,ok in zip(ids,*[np.split(net[key],4) for key in
                                              ('effect','shuffled','eligible')]):
        eq((ok&labels).sum(0),(ok&shuffled).sum(0))
    for i,past in zip(ids,np.split(w['prefix'],4)):
        tape = read(B71/f'train_{i}.zip')[1]
        x = tape['x']
        res = resources(i)
        inputs.append(np.stack([view(res,x,np.zeros(len(x),int),t,past,tape['hint'][:,t],
                       CAP-(past[:,:t]>=0).sum(1))[0] for t in range(T)],axis=1)[6144:])
    f = np.concatenate(inputs)
    dev = ~net['train']
    proposals = []
    for t in range(T):
        now,wait = mlp(sub(w,'step'+str(t)),f[:,t]).T
        proposals.append((now>0)&((now>wait)|(t==7)))
    eq(np.stack(proposals,1)&w['valid'][dev],net['proposed'])
    for name in ('agent','shuffle','raw'):
        m = sub(net,name)
        scores = f[:,:,1]/20 if name=='raw' else sigmoid(m,f)
        g = w['now'][dev]/4
        totals = []
        for c in m['grid']:
            event = net['proposed']&(scores>c)
            totals.append(g[event&(event.cumsum(1)==1)].sum())
        eq(totals,m['totals'])
        assert m['cut'][0]==m['grid'][np.argmax(totals)]


if __name__=='__main__':
    check()
