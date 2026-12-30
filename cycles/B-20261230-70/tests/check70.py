"""Audit warm starts, chronological replay, action costs and new physical outcomes."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train70 import (np,ROOT,B69,STORE,TRAIN,HOLD,LAWS,RUNS,read,sub,KEYS,
                     HISTORY,COPIES,filehash,decode)
sys.path.insert(0,str(B69.parent/'tests'))
from check69 import independent,response,grid,verify_action
from train69 import bank,load,candidates
from decide70 import WORLDS,POLICIES
eq = np.testing.assert_array_equal


def check_fit(k,tag):
    parent = B69/f'fit_{k}.zip'
    _,old = read(parent)
    h,d = read(STORE/f'fit_{k}_{tag}.zip')
    assert h['parent']==filehash(parent)
    eq(d['x'],old['token'])
    eq(d['times'],old['times'])
    original = np.concatenate([old['net__'+key].ravel() for key in KEYS])
    for key in KEYS:
        eq(d['old__'+key],old['net__'+key])
    if tag=='real':
        eq(d['y'],old['code']>0)
    for i in range(2):
        for j in range(2):
            mask = (np.arange(4096)%2==i)&(d['x']==j)
            for t in range(16):
                group = mask[:,None]&(d['times']==t)
                assert d['y'][group].sum()==(old['code'][group]>0).sum()
    times,y = d['times'][1::2],d['y'][1::2]
    scores = [0.]
    for name in COPIES:
        w = sub(d,name)
        if name!='old':
            eq(w['trace'][0],original)
            assert w['at'][0]==np.argmin(w['loss'])
            eq(w['trace'][w['at'][0]],np.concatenate([w[key].ravel() for key in KEYS]))
        _,params,e = decode(w)
        initial,a,b = params[d['x'][1::2]].T
        p = initial.copy()
        for j in range(8):
            # Closed form for skipped transitions, independent of the training loop.
            gap = times[:,j]-(times[:,j-1] if j else 0)
            fixed = a/(1+a-b)
            p = fixed+(p-fixed)*(b-a)**gap
            if j:
                np.testing.assert_allclose(w['pred'][:,j-1],e[0]+p*(e[1]-e[0]),atol=1.e-10)
                hidden = fixed+(initial-fixed)*(b-a)**times[:,j]
                np.testing.assert_allclose(w['blank'][:,j-1],e[0]+hidden*(e[1]-e[0]),atol=1.e-10)
            weights = np.where(y[:,j,None],e,1-e)*np.column_stack((1-p,p))
            p = weights[:,1]/weights.sum(1)
        pay = np.where(y[:,1:],1.,-3.)
        paid = (pay*(w['pred']>=.75)).mean(1)-.03125
        masked = (pay*(w['blank']>=.75)).mean(1)
        if name=='old':
            previous = paid
        else:
            scores.append(min(v.mean()-2*v.std(ddof=1)/np.sqrt(len(v))
                              for v in (paid,paid-masked,paid-previous)))
    np.testing.assert_allclose(d['scores'],scores,atol=1.e-12)
    assert np.argmax(scores)==d['choice'][0]
    return sub(d,COPIES[np.argmax(scores)])


def check():
    assert not set(TRAIN)&set(HOLD)
    models = load()
    plans = {}
    for k in RUNS:
        for tag in HISTORY:
            selected = check_fit(k,tag)
            plans[k,tag] = [grid(selected,j) for j in (0,1)]
    _,raw = read(STORE/'outcomes.zip')
    lines = pd.read_csv(ROOT/'results'/'lines.csv').set_index(['run','law','line','world','policy'])
    total = 0
    for line in HOLD:
        b = bank(line)
        for law in LAWS:
            _,out = read(STORE/f'choices_{line}_{law}.zip')
            _,prev = read(B69/f'choices_{line}_{law}.zip')
            truth = sub(raw,f'{line}_{law}')
            env = sub(out,'pool')
            y = independent(env['e'])[law][np.arange(2048),env['q'],env['s']].astype(int)
            eq(y,np.concatenate([out['audit_active'],truth['active']]))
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
                    assert all(len(np.unique(row))==128 for row in d[key])
                for wi,world in enumerate(WORLDS):
                    tok = wi%2
                    tag = HISTORY[wi//2]
                    name = f'{k}_{world}'
                    record = out
                    if wi>=2:
                        record = dict(out,state=np.zeros_like(out['state']),
                            coin=answer[d['audit']]^(out['uniform']>=d['p'][tok]))
                        hit = truth['uniform']<d['p'][tok]
                    else:
                        hit = np.where(out['state'][tok,:,:,None],y[d['future']],truth['coin'])==answer[d['future']]
                    verify_action(record,d,name,tok,plans[k,tag][tok])
                    for pol in POLICIES:
                        r = sub(out,name+'_'+pol)
                        assert (r['used'].sum(1)<=8).all()
                        given = r['give'][:,:,None]
                        utility = ((np.where(hit,1,-3)*given).sum()-.25*r['used'].sum())/hit.size
                        ref = lines.loc[(k,law,line,world,pol)]
                        assert abs(ref.utility-utility)<1e-10
                        assert ref.errors==(given&~hit).sum()
                        assert ref.started==(r['used'].sum(1)>0).sum()
                        total += hit.size
    print('OK. Inherited weights, no reset, archive split, controls, chronological forecasts and selection.')
    print('OK. Fresh histories, disjoint banks, physical masks, independent Bellman recursion, utility, budget.')
    print('Decisions incl. controls and repeated conditions:',total)


if __name__=='__main__':
    check()
