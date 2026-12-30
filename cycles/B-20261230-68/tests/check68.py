"""Recompute the evidence, controller and utility without the B68 decision functions."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train68 import (ROOT,B65,B67,HOLD,TRAIN,RUNS,STORE,LAWS,np,read,sub,bank,
                     filehash,Revised)
sys.path.insert(0,str(B65.parent/'tests'))
from check65 import independent,response
eq = np.testing.assert_array_equal


def forward(w,x):
    return 1/(1+np.exp(-(np.tanh(x@w['w']+w['b'])@w['u']+w['c'])))


def inspect_trial(d,a,world,judge,planner,target,b):
    f = d['future']
    mask = a['past_mask']
    eq(mask.mean(1),a['frac'])
    values = np.column_stack([forward(planner,np.column_stack((4*a['frac'],
              np.tile(arm,(4,1)))))*4.02-3.02 for arm in np.eye(2)])
    route = np.column_stack((np.zeros(4),values)).argmax(1)
    eq(route,a['route'])
    np.testing.assert_allclose(a['value'][:,1:],values,atol=1e-12)
    for i,ix in enumerate(a['ix']):
        sel = ix[ix>=0]
        cand = np.flatnonzero(mask[i])
        eq(sel,cand[np.argsort(d['priority'][i,cand])[:8]])
        assert np.all(a['all_code'][i,len(sel):]==-1)
        for j,h in enumerate(sel):
            r = d['prior'][i,h]
            truth = target[r]^(int(d['flip'][r]) if world=='blind' else 0)
            pair = d['pairs'][r]
            code = response(b['weights'][pair[truth]],b['tests'][pair[a['past_a'][i,h]]])
            assert code==a['all_code'][i,j]
    eq(a['code'],np.where(route[:,None]==2,a['all_code'],-1))
    n = (a['code']>=0).sum(1)
    info = np.column_stack((4*mask.mean(1),n/8,(a['code']>0).sum(1)/np.maximum(1,n)))
    return info


def check():
    assert not set(TRAIN)&set(HOLD)
    _,pool = read(STORE/'pool.zip')
    assert set(pool['ids'])==set(TRAIN)
    _,raw = read(STORE/'outcomes.zip')
    weights = {}
    for k in RUNS:
        weights[k] = []
        for tag in ('judge','planner'):
            h,w = read(STORE/f'{tag}_{k}.zip')
            assert h['parent']==filehash(B67/f'fit_{k}.zip')
            t = sub(w,'trial')
            assert ((t['code']>=0).sum(1)<=8).all()
            assert (t['code'][t['paid']==0]==-1).all()
            if tag=='planner':
                g = np.bincount(t['ep'],np.where(t['response']>0,1.,-3.),minlength=8192)
                eq(g-.25*(t['code']>=0).sum(1),128*t['gain'])
            weights[k].append(sub(w,'learner'))
    from train67 import load,issue,revise
    models = load()
    critics = {k:sub(read(B67/f'fit_{k}.zip')[1],'context') for k in RUNS}
    table = pd.read_csv(ROOT/'results'/'pooled.csv').set_index(['world','policy'])
    totals = {g:np.zeros(5,dtype=int) for g in ('clean','noise','blind','high','shift')}
    for line in HOLD:
        _,out = read(STORE/f'choices_{line}.zip')
        b = bank(line)
        for law in LAWS:
            d = sub(out,law)
            f = d['future']
            target = independent(d['e'])[law][np.arange(len(d['e'])),d['q'],d['s']].astype(int)
            eq(target[f],raw[f'{law}_{line}__active'])
            assert not set((f//2).flat)&set((d['prior']//2).flat)
            assert len(np.unique(d['prior']//2))==512 and len(np.unique(f//2))==512
            assert not set(map(bytes,d['e'][f.flatten()]))&set(map(bytes,d['e'][d['prior'].flatten()]))
            reader = Revised(650,law)
            for i,j in np.ndindex(f.shape):
                row = f[i,j]
                pair = d['pairs'][row]
                mem = reader.encode(map(int,d['e'][row]))
                assert reader.query(mem,int(d['q'][row]),int(d['s'][row]))==target[row]
                eq([[response(b['weights'][v],b['tests'][p]) for p in pair] for v in pair],
                     raw[f'{law}_{line}__code'][i,j])
            for k in RUNS:
                judge,planner = weights[k]
                noise = sub(out,f'{law}_{k}_noise')
                for world,idx in zip(totals,[0,1,1,2,1]):
                    a = sub(out,f'{law}_{k}_{world}')
                    if world in ('blind','shift'):
                        for field in ('a','request','reopen','past_a','past_mask','ix','route','free'):
                            eq(a[field],noise[field])
                    if world=='shift':
                        eq(a['agent'],noise['agent'])
                    info = inspect_trial(d,a,world,judge,planner,target,b)
                    v = issue(d['bits'],1-(12-d['counts'][idx])/6,models[k])
                    q = revise(v,critics[k],'context')
                    dispute = (q<.75)&(v['a']!=2)
                    eq(a['reopen'],dispute[f])
                    eq(a['a'],v['a'][f])
                    eq(a['past_mask'],dispute[d['prior']])
                    eq(a['past_a'],v['a'][d['prior']])
                    eq(a['request'],v['route'][f])
                    base = np.column_stack((v['p'],q,v['count']/12,np.eye(3)[v['route']],v['reply']==-1))
                    x = np.column_stack((base[f.ravel()],np.repeat(info,256,axis=0)))
                    p = forward(judge,x).reshape(f.shape)
                    np.testing.assert_allclose(p,a['p'],atol=1e-7)
                    eq(a['agent'],(p>=.75)&dispute[f]&(a['route'][:,None]!=0))
                    y = target[f].copy()
                    if world in ('blind','shift'):
                        y ^= d['flip'][f]&dispute[f]
                    claimed = (v['a'][f]!=2)&(~dispute[f]|a['agent'])
                    totals[world] += [claimed.sum(),(claimed&(y!=v['a'][f])).sum(),
                        (a['request']>0).sum(),(a['code']>=0).sum(),a['agent'].sum()]
    for group,total in totals.items():
        row = table.loc[(group,'agent')]
        eq(total,row[['answers','errors','requests','audits','restored']].values)
        a,e,r,n,_ = total
        assert abs(row.utility-(a-4*e-.12*r-.5*n)/102400)<1e-12
        print(group,total.tolist())
    print('OK. Split, probe masks, paired inputs, sampling, decision and net utility in all five worlds.')


if __name__=='__main__':
    check()
