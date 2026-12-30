"""Reconstruct potential outcomes, histories, choices, and primary gates independently."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train76 import np,STORE,OUT,read,sha

eq = np.testing.assert_array_equal
scenes = ['stable','source','price','both','matched','early','late','restore']
slots = np.arange(4)
n = 256
i = np.arange(n)
t = np.arange(64)[:,None]
paths = [STORE/f'fit_{k}.zip' for k in range(8)]
models = [read(f)[1] for f in paths]
base = read(STORE/'baseline.zip')[1]
alpha,beta = base['best']
eq(base['scores'][base['scores'][:,2].argmin(),:2],[alpha,beta])
rng = np.random.default_rng(7603)
u = rng.random((3,64,n,4))
random = rng.integers(4,size=(64,n))
tape = read(STORE/'tape.zip')[1]
eq(u,tape['u'])
eq(random,tape['random'])
manifest = [sha(f) for f in paths+[STORE/'baseline.zip',STORE/'tape.zip']]
stats = {}
total = 0


def network(m,loss,diff,stop):
    h = np.zeros((n,16))
    a = []
    for j in range(64):
        pick = (m['y'].T @ h.T+m['d'][:,None]).argmax(0)
        a.append(pick)
        if j>=stop:
            continue
        x = np.column_stack([loss[j]/6,pick[:,None]==slots,diff[j],h])
        f = x @ m['w']+m['b']
        h = h+(np.tanh(f[:,:16])-h)/(1+np.exp(-f[:,16:]))
    return np.array(a)


def empirical(loss,d):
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
for sc in scenes:
    b = {'early':20,'late':44,'restore':20}.get(sc,32)
    moved = (t>=b)&((t<44)|(sc!='restore'))
    failed = moved& (sc in ['source','both','early','late','restore'])
    swapped = moved& (sc not in ['source','stable'])
    p = np.where(slots>=2,.25,np.where(failed,.4,.1))
    mean = np.where(swapped==(slots%2),3.,1.2)*np.where(moved&(sc=='matched'),13/7,1)
    risk = p*mean
    benefit = .95*risk-.05*(1-p)*mean[:,[1,0,3,2]]
    best = benefit.argmax(1)
    truth = (u[0]<p[:,None,:])^(slots%2)
    sensor = truth^(u[1]<.05)
    penalty = np.where(5*u[2]+1<np.where(truth==1,mean[:,None,0:1],mean[:,None,1:2]),6,1)
    meta,r = read(STORE/f'{sc}.zip')
    assert meta['scene']==sc and meta['parents']==manifest
    if sc=='stable':
        stable = r
    for key in r:
        # Before the intervention freeze must match the unfrozen stable network.
        # The stable freeze control stops at 32, whereas the late one stops at 44.
        ref = stable[key][:,:b].copy()
        ref[8:16] = ref[:8]
        eq(r[key][:,:b],ref)
    assert len(set(meta['names']))==len(r['a'])==31
    for q,name in enumerate(meta['names']):
        a,loss,d = (r[key][q] for key in ('a','loss','diff'))
        assert a.shape==(64,n) and ((a>=0)&(a<=3)).all()
        buys = a[:,:,None]==slots
        eq(buys.sum((0,2)),np.full(n,64))
        executed = np.where(buys,sensor,slots%2)
        eq(loss,(truth!=executed)*penalty)
        eq(d,(executed!=slots%2).any(2))
        if name.startswith(('net','freeze')):
            eq(a,network(models[int(name[-1])],loss,d,b if name.startswith('freeze') else 64))
        elif name.startswith('sham'):
            eq(a,stable['a'][int(name[-1])])
        elif name=='rule':
            eq(a,empirical(loss,d))
        elif name=='oracle':
            eq(a,np.tile(best[:,None],(1,n)))
        elif name=='random':
            eq(a,random)
        else:
            assert (a==['a0','a1','b0','b1'].index(name)).all()
        later = a[-16:]
        stats[sc,name] = np.array([(later<=1).mean(),(later%2).mean(),
            (later==best[-16:,None]).mean(),loss[32:].sum()/(32*n)])
        for label,l,h in [('full',0,64),('end',48,64),('post',32,64),('early6',b,b+6)]:
            v = scores.loc[sc,label,name]
            cost = risk.sum(1)[:,None]-benefit[t,a]
            np.testing.assert_allclose([v.checks,v.loss,v.expected],[h-l,loss[l:h].sum()/((h-l)*n),cost[l:h].mean()])
        total += a.size
print('OK. Shared prefixes, closed-loop network and controls, sensor, direction, penalty, totals.')
print('Purchases',total,'cases',total*4,'series',total//64,'budget 64 in every series.')
criteria = pd.read_csv(OUT/'criteria.csv')
for k in range(8):
    who = f'net{k}'
    a,b,c,d,e = [stats[sc,who] for sc in scenes[:5]]
    delta = np.stack([b-a,d-c,c-a,d-b,b-e])
    src = delta[:2,0]
    price = delta[2:4,1]
    side = max(abs(delta[0,1]),abs(delta[1,1]),abs(delta[2,0]),abs(delta[3,0]))
    def mix(name):
        return np.mean([stats[s,name][-1] for s in scenes[:4]])
    best_const = min(mix(s) for s in ('a0','a1','b0','b1'))
    ok = (min(*src,*price,delta[4,0],-delta[4,1])>=.4 and side<=.15 and
          min(a[2],b[2],c[2],d[2])>=.6 and mix(who)<min(mix(f'freeze{k}'),best_const)
          and a[3]-stats['stable','b0'][3]<=.1)
    assert criteria.passed[k]==ok
    np.testing.assert_allclose(criteria.vs_rule[k],mix(who)-mix('rule'))
print('OK. Primary gates, comparison to calibrated control.')
