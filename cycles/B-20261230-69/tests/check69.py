"""Numerical gradient, independent grid recursion, physical probes and paired timelines."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train69 import (ROOT,B65,STORE,TRAIN,HOLD,RUNS,LAWS,np,read,sub,bank,init,
                     objective,counts,load,candidates)
sys.path.insert(0,str(B65.parent/'tests'))
from check65 import independent,response
eq = np.testing.assert_array_equal


def gradient():
    r = np.random.default_rng(42)
    w = init(95)
    args = (r.integers(2,size=20),*counts(r.integers(16,size=(20,8)),r.random((20,8))<.7))
    _,g = objective(w,*args)
    for k in g:
        for i in np.ndindex(g[k].shape):
            original = w[k][i]
            w[k][i] = original+1e-5
            plus = objective(w,*args)[0]
            w[k][i] = original-1e-5
            minus = objective(w,*args)[0]
            w[k][i] = original
            assert abs((plus-minus)/2e-5-g[k][i])<1e-8


def grid(w,token):
    e = 1/(1+np.exp(-w['emit']))
    prior,a,b = 1/(1+np.exp(-(np.tanh(w['emb'][token])@w['head']+w['bias'])))
    x = np.arange(1001)/1000
    prob = e[0]+x*(e[1]-e[0])
    reward = np.maximum(0,32*prob-24)
    prev = np.zeros((9,len(x)))
    delta = np.zeros((16,9,len(x)))
    for t in range(15,-1,-1):
        curr = np.empty_like(prev)
        for j in range(9):
            end = reward+np.interp(a+x*(b-a),x,prev[j])
            curr[j] = end
            if j:
                ask = -.25
                for l in (e,1-e):
                    pr = l[0]*(1-x)+l[1]*x
                    ask = ask+pr*np.interp(l[1]*x/pr,x,curr[j-1])
                delta[t,j] = ask-end
                curr[j] = np.maximum(end,ask)
        prev = curr
    return e,prior,a,b,x,delta


def verify_action(out,d,world,wi,model):
    e,prior,a,b,x,delta = model
    r = sub(out,world+'_agent')
    left = np.full(64,8)
    p = np.full(64,prior)
    for t in range(16):
        for j in range(9):
            continuing = r['used'][:,t]>=j
            if not continuing.any():
                break
            ix = np.flatnonzero(continuing)
            ask = np.zeros(64,bool)
            for budget in np.unique(left[ix]):
                sel = ix[left[ix]==budget]
                ask[sel] = np.interp(p[sel],x,delta[t,budget])>0
            eq(ask,r['used'][:,t]>j)
            if not ask.any():
                break
            row = d['audit'][ask,t,j]
            y = np.where(out['state'][wi,ask,t],out['audit_active'][row],out['coin'][ask,t,j])
            success = y==d['a'][row]
            l = np.where(success[:,None],e,1-e)
            v = np.column_stack((1-p[ask],p[ask]))*l
            p[ask] = v[:,1]/v.sum(1)
            left[ask] -= 1
        chance = e[0]+(e[1]-e[0])*p
        np.testing.assert_allclose(chance,r['prob'][:,t],atol=1.e-7)
        eq(chance>=.75,r['give'][:,t])
        p = a+(b-a)*p
    assert (left>=0).all()


def check():
    gradient()
    assert not set(TRAIN)&set(HOLD)
    _,pool = read(STORE/'pool.zip')
    assert set(pool['ids'])==set(TRAIN)
    _,raw = read(STORE/'outcomes.zip')
    grids = {}
    models = load()
    for k in RUNS:
        _,w = read(STORE/f'fit_{k}.zip')
        assert w['code'].shape==(4096,8)
        eq(w['code']>0,w['active']==w['answer'])
        grids[k] = [grid(sub(w,'net'),i) for i in range(2)]
    lines = pd.read_csv(ROOT/'results'/'lines.csv').set_index(['run','law','line','world','policy'])
    total = 0
    for line in HOLD:
        b = bank(line)
        for law in LAWS:
            _,out = read(STORE/f'choices_{line}_{law}.zip')
            truth = sub(raw,f'{line}_{law}')
            env = sub(out,'pool')
            y = independent(env['e'])[law][np.arange(2048),env['q'],env['s']].astype(int)
            eq(y,np.concatenate([out['audit_active'],truth['active']]))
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
                    assert all(len(np.unique(row))==128 for row in d[key])
                for wi,world in enumerate(('slow','fast','good','bad','fall','rise')):
                    name = f'{k}_{world}'
                    verify_action(out,d,name,wi,grids[k][int(wi>0)])
                    if wi>=4:
                        twin = str(k)+('_good_agent' if wi==4 else '_bad_agent')
                        for field in ('used','give','prob'):
                            sel = np.arange(16)<out['switch'][:,None]
                            eq(out[twin+'__'+field][sel],out[name+'_agent__'+field][sel])
                    future = d['future']
                    hit = np.where(out['state'][wi,:,:,None],y[future],truth['coin'])==answer[future]
                    for pol in ('agent','front','periodic','static','swap'):
                        r = sub(out,name+'_'+pol)
                        assert (r['used'].sum(1)<=8).all()
                        given = r['give'][:,:,None]
                        utility = ((np.where(hit,1,-3)*given).sum()-.25*r['used'].sum())/hit.size
                        ref = lines.loc[(k,law,line,world,pol)]
                        assert abs(ref.utility-utility)<1e-10
                        assert ref.errors==(given&~hit).sum()
                        total += hit.size
    print('OK. Gradients, independent Bellman recursion, paired prefixes, physical outcomes and budget.')
    print('Decisions incl. controls and repeated conditions:',total)


if __name__=='__main__':
    check()
