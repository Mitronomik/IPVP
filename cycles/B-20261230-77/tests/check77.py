"""Reconstruct B77 interventions and gates independently from the saved randomness."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train77 import np,STORE,B76,OUT,read,sha
eq = np.testing.assert_array_equal
scenes = ['return','brief','short','long','early','late','never','stable','novel']
n = 512
slots = np.arange(4)
i = np.arange(n)
t = np.arange(64)[:,None]
folders = [STORE,B76/'artifacts']
paths = [d/f'fit_{k}.zip' for d in folders for k in range(8)]
models = [read(f)[1] for f in paths]
for k in range(8):
    meta = read(paths[k])[0]
    assert meta['previous']==sha(paths[k+8]) and meta['base']==sha(B76/'src/train76.py')
paths += [d/'baseline.zip' for d in folders]
controls = []
for f in paths[-2:]:
    base = read(f)[1]
    eq(base['scores'][base['scores'][:,2].argmin(),:2],base['best'])
    controls.append(base['best'])
manifest = [sha(f) for f in paths+[STORE/'tape.zip']]
rng = np.random.default_rng(7703)
tape = read(STORE/'tape.zip')[1]
eq(rng.random((3,64,256,4)),tape['u'])
eq(rng.integers(2,size=256,dtype='i1'),tape['middle'])
eq(rng.integers(4,size=(64,256),dtype='i1'),tape['rand'])
u = tape['u'][:,:,i//2]
mid = tape['middle'][i//2]
old = 2+i%2
total = 0


def network(m,loss,diff,stop,forced=None):
    h = np.zeros((n,16))
    a = []
    for j in range(64):
        if j==16 and forced is not None:
            h = h.reshape(256,2,16)[:,::-1].reshape(n,16)
        pick = (m['y'].T @ h.T+m['d'][:,None]).argmax(0)
        if forced is not None and 16<=j<36:
            pick = forced[j]
        a.append(pick)
        if j>=stop:
            continue
        x = np.column_stack([loss[j]/6,pick[:,None]==slots,diff[j],h])
        f = x @ m['w']+m['b']
        h = h+(np.tanh(f[:,:16])-h)/(1+np.exp(-f[:,16:]))
    return np.array(a)


def empirical(loss,d,alpha,beta):
    prob = np.full((n,2),.25)
    cost = np.full((n,2),2.1)
    picks = []
    for j in range(64):
        values = []
        for pos in slots:
            p,c = prob[:,pos//2],cost[:,pos%2]
            values.append(.95*p*c-.05*(1-p)*cost[:,1-pos%2])
        pick = np.argmax(values,0)
        picks.append(pick)
        reverse = np.zeros((n,4),bool)
        reverse[i,pick] = d[j]
        original_error = (loss[j]>0)!=reverse
        prob += alpha*((original_error[:,::2]*1.+original_error[:,1::2])/2-prob)
        for z in range(2):
            errors = np.where(((slots%2)^reverse)==z,loss[j],0)
            count = np.count_nonzero(errors,axis=1)
            mean = errors.sum(1)/np.clip(count,1,None)
            cost[:,z] += (1-(1-beta)**count)*(mean-cost[:,z])
    return np.array(picks)


scores = pd.read_csv(OUT/'runs.csv').set_index(['scene','window','who'])
pairs = {}
for sc in scenes:
    bad = np.zeros(64,bool)
    if sc!='stable':
        bad[16:{'early':30,'late':44,'never':64}.get(sc,36)] = True
    if sc in ('short','brief','long'):
        bad[dict(short=38,brief=42,long=48)[sc]:] = True
    price = np.where(bad[:,None],mid,i%2)
    if sc=='novel':
        price[36:] ^= 1
    best = price+2*(~bad[:,None])
    p = np.where(slots>=2,.25,np.where(bad[:,None,None],.40,.10))
    c = np.where(price[:,:,None]==slots%2,3.,1.2)
    gain = .95*p*c-.05*(1-p)*c[:,:,[1,0,3,2]]
    eq(gain.argmax(-1),best)
    truth = (u[0]<p)^(slots%2)
    sensor = truth^(u[1]<.05)
    penalty = np.where(5*u[2]+1<np.where(truth==1,c[:,:,0:1],c[:,:,1:2]),6,1)
    meta,r = read(STORE/f'{sc}.zip')
    assert meta['scene']==sc and meta['parents']==manifest
    names = meta['names']
    assert len(set(names))==len(r['a'])==(44 if sc in scenes[:2] else 36 if sc=='novel' else 28)
    if sc in scenes[:2]:
        pairs[sc] = r
    for q,name in enumerate(names):
        a,loss,d = (r[key][q] for key in ('a','loss','diff'))
        assert a.shape==(64,n) and ((a>=0)&(a<=3)).all()
        buys = a[:,:,None]==slots
        eq(buys.sum((0,2)),np.full(n,64))
        executed = np.where(buys,sensor,slots%2)
        eq(loss,(truth!=executed)*penalty)
        eq(d,(executed!=slots%2).any(2))
        if name.startswith(('net','old','freeze','swap')):
            k = int(name[-1])
            model = models[k+8*name.startswith('old')]
            force = r['a'][names.index('net'+str(k))] if name.startswith('swap') else None
            eq(a,network(model,loss,d,42 if name.startswith('freeze') else 64,force))
        elif name.startswith('sham'):
            assert sc in scenes[:2]
        elif name in ('rule','rule76'):
            eq(a,empirical(loss,d,*controls[int(name=='rule76')]))
        elif name=='oracle':
            eq(a,best)
        elif name=='random':
            eq(a,tape['rand'][:,i//2])
        else:
            raise ValueError(name)
        cost = (p*c).sum(2)-gain[t,i,a]
        for label,l,h in [('full',0,64),('initial',8,16),('bad',28,36),('shared',36,42),
                          ('post',42,64),('first6',42,48),('middle',48,56),('end',56,64)]:
            v = scores.loc[sc,label,name]
            np.testing.assert_allclose([v.checks,v.loss,v.expected,v.correct,v.original],
                [h-l,loss[l:h].sum()/((h-l)*n),cost[l:h].mean(),(a[l:h]==best[l:h]).mean(),
                 (a[l:h]==old).mean()])
        total += a.size
print('OK. Weights, histories, swaps, all control policies, outcomes, spending and totals.')
print('Purchases',total,'cases',total*4,'series',total//64,'budget 64 in every series.')
a,b = pairs.values()
for key in a:
    eq(a[key][:,:42],b[key][:,:42])
eq(a['a'][np.arange(44)!=41,42],b['a'][np.arange(44)!=41,42])
eq(a['a'][32:40],b['a'][:8])
eq(b['a'][32:40],a['a'][:8])
print('OK. Common past through step 42, same causal action at 43, exchanged continuation controls.')
criteria = pd.read_csv(OUT/'criteria.csv')
for k in range(8):
    x,y = a['a'][k],b['a'][k]
    initial = (x[8:16]==old).sum(0)
    bad = (x[28:36]==mid).sum(0)
    q = (initial>=5)&(bad>=5)
    hit1 = (x[-8:]==old).sum(0)
    hit2 = (y[-8:]==mid).sum(0)
    win = q&(hit1>=5)&(hit2>=5)
    gap = (x==old).astype(float)-(y==old)
    def cost(index):
        return sum(v['loss'][index,42:].sum() for v in (a,b))
    passed = (min(initial.mean(),bad.mean())>=4.8 and min(hit1.mean(),hit2.mean())>=6
            and (y[-8:]==old).mean()<=.15 and gap[-8:].mean()>=.60 and gap[-16:-8].mean()>=.35
            and q.mean()>=.30 and win.sum()>=.65*q.sum()
            and cost(k)<min(cost(k+j) for j in (8,16,32)))
    row = criteria.iloc[k]
    assert passed==row.passed and row.n==q.sum() and row.success==win.sum()
    mem = (x[36:42]==old).mean()-(a['a'][24+k,36:42]==old).mean()
    np.testing.assert_allclose(mem,row.memory,atol=1e-12)
print('OK. Per-training gates, joint recovery and early-state intervention.')
