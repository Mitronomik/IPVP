"""Reconstruct choices without the policy loop and verify paid information boundaries."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train75 import (np,ROOT,B69,B70,B71,B72,B73,B74,STORE,HOLD,LAWS,T,SIZE,CAP,RUNS,read,sub,
                     HISTORY,filehash)
from train71 import COPIES,decode
from decide75 import B65,SCENES,CASES,M,bank,load,candidates
from train69 import TRAIN
sys.path.insert(0,str(B65.parent/'tests'))
from check65 import independent,response
eq = np.testing.assert_array_equal


def weights(k):
    path = B74/f'fit_{k}.zip'
    h,w = read(path)
    meta,fit = read(STORE/f'fit_{k}.zip')
    assert meta == dict(held=k,train=h['train'],parent=filehash(path))
    for tag in ('moving','fixed'):
        v = sub(fit,tag)
        assert v['choice'][0]==v['trace'][-1].argmax()
    ids = [i for i in RUNS if i!=k]
    eq(h['train'],ids)
    eq(h['base'],[filehash(B69/f'fit_{i}.zip') for i in ids])
    eq(h['models'],[filehash(B70/f'fit_{i}_{a}.zip') for i in ids for a in HISTORY])
    assert h['held']==k and h['probe']==filehash(B71/f'fit_{k}.zip')
    hp,base = read(B71/f'fit_{k}.zip')
    eq(hp['train'],ids)
    for name in ('a','b','c','d'):
        eq(base['probe__'+name],w['probe__'+name])
    _,a = read(B70/f'fit_{k}_real.zip')
    models = [decode(sub(a,m))[1:] for m in ['old',COPIES[a['choice'][0]]]]
    assert (not np.array_equal(models[0][1],models[1][1]))==(k in (661,663,664))
    rate = np.array([a['y'][a['x']==x].mean() for x in (0,1)])
    c = a['y']-rate[a['x'],None]
    hint = (c[:,:-1]*c[:,1:]).mean()
    return sub(w,'net'),sub(w,'probe'),models,hint,rate,fit


def mlp(w,f):
    return w['d']+np.tanh(w['b']+f@w['a'])@w['c']


def features(model,tok):
    p = model[0][tok,0]
    a,b = model[1]
    q = a*(1-p)+b*p
    variance = (a-b)**2*p*(1-p)
    return 2*tok-1,5*(q-.75),5*variance/q,5*variance/(1-q)


def actions(d,run,out):
    net,probe,models,hint,rate,fit = run
    eq(d['rate'],rate)
    for r,(scene,policy) in enumerate(CASES):
        s = out['signal'][SCENES.index(scene)]
        p = d['plan'][r]
        order = p>=2
        paid = out['check']
        eq(d['paid'][r],np.where(order,paid,-1))
        agent = CASES.index((scene,'agent'))
        t = np.arange(M)
        tok = np.indices(p.shape)[0]
        if policy not in ('even_n','rand_n'):
            ref = CASES.index(('stable',policy))
            b = dict(stable=64,drop20=20,drop32=32,drop44=44,restore=20)[scene]
            eq(s[:,:b],out['signal'][0,:,:b])
            for key in ('node','plan','paid','buy','seen','give'):
                eq(d[key][r,:,:b],d[key][ref,:,:b])
        if policy in ('agent','fixed','sham'):
            from scipy.special import softmax
            v = sub(fit,'fixed' if policy=='fixed' else 'moving')
            w = {k:v[k][v['choice'][0]] for k in ('a','b','c','d','transition')}
            state = d['node'][r]
            assert (state[:,0]==0).all() and (state>=0).all() and (state<4).all()
            x = np.stack([*features(models[0],tok),*[state==a for a in range(4)],2*s-1],axis=2)
            def inverse(logits,uniform):
                c = softmax(logits,axis=-1).cumsum(-1)
                return (c[...,:3]<=uniform[...,None]).sum(-1)
            eq(p,inverse(mlp(w,x),out['plan_u']))
            ref = out['signal'][0] if policy=='sham' else s
            event = np.where(order,np.where(ref==paid,1,2),0)
            nxt = inverse(w['transition'][state,event],out['memory_u'])
            eq(state[:,1:],nxt[:,:-1])
        elif policy=='old':
            def past(a):
                return a.cumsum(1)-a
            n = past(order)
            agree = past(order&(s==paid))
            f = np.stack([*features(models[0],tok),2*s-1,(2*agree-n)/(n+1),
                          n/(n+4),np.log(1+n-agree)/4],axis=2)
            v = mlp(net,f)
            eq(p,np.concatenate([np.zeros((*p.shape,1)),v],axis=2).argmax(2))
        elif policy in ('even_n','rand_n'):
            count = (d['plan'][agent]>=2).sum(1)
            eq(order.sum(1),count)
            if policy=='even_n':
                eq(order.cumsum(1),np.floor(.5+count[:,None]*(t+1)/64))
            else:
                for i in range(2):
                    eq(np.flatnonzero(order[i]),np.sort(np.argsort(out['order_u'][i])[:count[i]]))
            eq(p,np.where(order,2,s))
        else:
            expected = dict(trust=s,always=2,never=0,period=np.where((t+1)%8==0,2,s),
                            random=np.where(out['order_u']<1/8,2,s))[policy]
            eq(p,np.broadcast_to(expected,p.shape))
        eq(d['buy'][r],np.choose(p,[False,True,paid==1,paid==0]))
    # Chronological filtering on full two-state probability vectors.
    shape = d['buy'].shape
    tok = np.indices(shape)[1].ravel()
    chosen = d['buy'].ravel().astype(int)
    p,a,b = np.stack([m[0] for m in models])[chosen,tok].T
    e = np.stack([m[1] for m in models])[chosen]
    belief = np.stack((1-p,p),axis=1)
    trans = np.stack((1-a,a,1-b,b),axis=1).reshape(-1,2,2)
    budget = 8-2*chosen-(d['plan'].ravel()>=2)
    for t in range(T):
        seen = d['seen'][...,t].ravel()
        q = (belief*e).sum(1)
        yes = (belief*e*e).sum(1)/q
        no = (belief*(1-e)*e).sum(1)/(1-q)
        f = np.stack([2*tok-1,np.full(len(q),20*hint),5*(q-.75),5*(yes-q),5*(q-no),
                      budget/8,np.full(len(q),1-t/8)],axis=1)
        pay = mlp(probe,f)
        gain = pay[:,0]*(yes>=.75)+pay[:,1]*(no>=.75)-pay.sum(1)*(q>=.75)
        ask = (budget>0)&(gain>.25/16)
        eq(seen>=0,ask)
        budget -= ask
        mass = belief*np.where(seen[:,None]==1,e,1-e)
        belief = np.where(ask[:,None],mass/mass.sum(1,keepdims=True),belief)
        eq(d['give'][...,t].ravel(),(belief*e).sum(1)>=.75)
        belief = (belief[:,:,None]*trans).sum(1)
    assert (budget>=0).all()


def check():
    assert not set(TRAIN)&set(HOLD)
    models = load()
    plans = {k:weights(k) for k in RUNS}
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
            for folder in (B69,B70,B71,B72,B73,B74):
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
                actions(d,plans[k],out)
                for tok in (0,1):
                    z = out['world'][tok].astype(bool)
                    def success(pool,coin,uniform,state,active):
                        v = np.where(state,y[pool],coin)
                        return np.where(active,v==answer[pool],uniform<d['rate'][tok])
                    measured = success(d['audit'],out['coin'],out['uniform'],out['state'][tok],z[:,None])
                    hit = success(d['future'],truth['coin'],truth['uniform'],out['state'][tok,:,:,None],z[:,None,None])
                    for r,(scene,policy) in enumerate(CASES):
                        ask = d['seen'][r,tok]>=0
                        eq(d['seen'][r,tok],np.where(ask,measured,-1))
                        buy = d['buy'][r,tok]
                        check = d['paid'][r,tok]>=0
                        cost = ask.sum(1)+2*buy+check
                        assert (cost<=8).all()
                        given = d['give'][r,tok,:,:,None]
                        s = out['signal'][SCENES.index(scene),tok].astype(bool)
                        ref = lines.loc[(k,law,line,tok,scene,policy)]
                        net = (np.where(hit,1,-3)*given).sum((1,2))-.25*cost
                        assert ref.net==net.sum() and ref.errors==(given&~hit).sum()
                        assert ref.reviews==buy.sum() and ref.probes==ask.sum()
                        assert ref.checks==check.sum()
                        assert ref.maximum==cost.max() and ref.spend==cost.sum()
                        assert ref.blocked==(s&~z&check&~buy).sum()
                        assert ref.post_net==net[32:].sum() and ref.post_checks==check[32:].sum()
                        assert ref.late_checks==check[48:].sum()
                        assert ref.late_fp==(s&~z)[48:].sum()
                        assert ref.late_blocked==(s&~z&check&~buy)[48:].sum()
                        if scene in ('stable','drop32'):
                            quiet = np.array_equal(d['plan'][r,tok,28:32],s[28:32])
                            assert ref.quiet==quiet and ref.resume12==(quiet and check[32:44].any())
                        total += hit.size
    print('OK. Model ancestry, independent plan reconstruction and strictly prior paid histories.')
    print('OK. Physical outcomes, disjoint banks, filtering, response branches, costs and utility.')
    print('Cells',len(lines),'decisions including controls',total)


if __name__=='__main__':
    check()
