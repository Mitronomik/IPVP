"""Reconstruct choices, interventions and losses independently of the trial loops."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train79 import np,STORE,B76,B78,OUT,read,sha
eq = np.testing.assert_array_equal
scenes = ['full','source','price','none']
n = 512
slots = np.arange(4)
i = np.arange(n)
t = np.arange(64)[:,None]
paths = [d/f'fit_{k}.zip' for d in (STORE,B78/'artifacts') for k in range(8)]
models = [read(f)[1] for f in paths]
for k in range(8):
    meta = read(paths[k])[0]
    assert meta['previous']==sha(paths[k+8]) and meta['base']==sha(B76/'src/train76.py')
paths.extend([STORE/'constant.zip',B78/'artifacts/baseline.zip'])
grid = read(paths[-2])[1]
const = grid['best'][0]
assert const==grid['grid'][grid['grid'][:,1].argmin(),0]
base = read(paths[-1])[1]
alpha,beta = base['best']
eq(base['scores'][base['scores'][:,2].argmin(),:2],[alpha,beta])
total = 0


def old(m,loss,diff):
    h = np.zeros((n,16))
    a = []
    for j in range(64):
        pick = (m['y'].T @ h.T+m['d'][:,None]).argmax(0)
        a.append(pick)
        x = np.column_stack([loss[j]/6,pick[:,None]==slots,diff[j],h])
        f = x @ m['w']+m['b']
        h = h+(np.tanh(f[:,:16])-h)/(1+np.exp(-f[:,16:]))
    return np.array(a)


def stats(a,loss,d):
    # Reconstruct observed error, signed severity and opportunities.
    change = (a[:,:,None]==slots)&d[:,:,None]
    original = np.logical_xor(loss>0,change)
    aerr = original[:,:,0]*1.+original[:,:,1]
    polarity = np.where(change,1-slots%2,slots%2)
    high = np.where(loss==6,.78,np.where(loss>0,-.22,0))
    signed = (high*(2*polarity-1)/.18).sum(-1)
    count = (loss!=0).sum(-1)
    seq = np.stack(((.5-aerr)/.15,signed,np.full_like(aerr,2),count),axis=2)
    prefix = np.zeros((65,n,4))
    prefix[1:] = seq.cumsum(0)
    stamp = np.arange(64)
    def window(begin,end):
        z = prefix[end]-prefix[begin]
        w = z.copy()
        w[:,:,:2] /= 2+z[:,:,2:]
        w[:,:,2:] /= 16
        return np.maximum(-1.5,np.minimum(w,1.5))
    latest = np.maximum(0,stamp-10)
    return np.concatenate([window(0,np.minimum(stamp,12)),window(latest,stamp),
          window(np.maximum(0,stamp-20),latest),window(np.maximum(0,stamp-4),stamp)],axis=-1)


def verify_policy(name,a,loss,d,log):
    if name.startswith('old78'):
        eq(a,old(models[8+int(name[-1])],loss,d))
        return
    x = stats(a,loss,d)
    fixed = dict(zero=0.,constant=const,archive=1.)
    changes = ['swap','mean','drop_s','drop_p']
    if name in fixed:
        kind = name
        g = np.full((64,n,2),fixed[name])
    else:
        kind,k = name.rsplit('_',1)
        k = int(k)
        m = models[k]
        head = 'one_' if kind=='common' else 'two_'
        hidden = np.tanh(x @ m[head+'w']+m[head+'b'])
        g = 1/(1+np.exp(-(hidden @ m[head+'y']+m[head+'d'])))
        g = np.broadcast_to(g,(64,n,2)).copy()
    def policy(tag):
        w = g.copy()
        if tag=='swap':
            w[36:] = g[36:,:,::-1]
        elif tag=='mean':
            w[36:] = g[36:].mean(2,keepdims=True)
        elif tag=='drop_s':
            w[36:,:,0] = 0.
        elif tag=='drop_p':
            w[36:,:,1] = 0.
        z = x[:,:,4:6]+w*(x[:,:,:2]-x[:,:,4:6])
        return (z[:,:,1]>0).astype(int)+2*(z[:,:,0]>0)
    eq(a,policy(kind))
    if kind=='net':
        eq(np.rint(65535*g),log['g'][k])
        for z,cf in enumerate(changes):
            eq(log['cf'][k,z],policy(cf)[36:])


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


scores = pd.read_csv(OUT/'runs.csv').set_index(['panel','scene','who','window'])
crit = pd.read_csv(OUT/'criteria.csv').set_index(['panel','run'])
for j,panel in enumerate(['test','confirm']):
    rng = np.random.default_rng([7903,j])
    tape_path = STORE/(panel+'_tape.zip')
    tape = read(tape_path)[1]
    eq(rng.random((3,64,128,4)),tape['u'])
    eq(rng.integers(4,size=(64,128),dtype='i1'),tape['rand'])
    u = tape['u'][:,:,i//4]
    manifest = [sha(f) for f in paths+[tape_path]]
    starts = i%4
    first_s,first_p = starts//2,starts%2
    table = {}
    for sc in scenes:
        s = np.where(t<16,first_s,1-first_s)
        v = np.where(t<16,first_p,1-first_p)
        if sc in ('source','full'):
            s[36:] = first_s
        if sc in ('price','full'):
            v[36:] = first_p
        p = np.where(slots>=2,.25,np.where(s[:,:,None]==0,.40,.10))
        c = np.where(v[:,:,None]==slots%2,3.,1.2)
        gain = .95*p*c-.05*(1-p)*c[:,:,[1,0,3,2]]
        eq(gain.argmax(-1),2*s+v)
        truth = (u[0]<p)^(slots%2)
        sensor = truth^(u[1]<.05)
        penalty = np.where(5*u[2]+1<np.where(truth==1,c[:,:,0:1],c[:,:,1:2]),6,1)
        meta,r = read(STORE/f'{panel}_{sc}.zip')
        assert meta['panel']==panel and meta['scene']==sc and meta['parents']==manifest
        names = meta['names']
        assert len(set(names))==len(r['a'])==62
        info,log = read(STORE/f'{panel}_{sc}_weights.zip')
        assert info['parent']==sha(STORE/f'{panel}_{sc}.zip') and info['scale']==65535
        table[(sc,'g')] = log['g']/65535
        if sc=='full':
            prefix = {k:a[:,:36] for k,a in r.items()}
            first = r['a'][:-1,36]
        for k in r:
            eq(prefix[k],r[k][:,:36])
        eq(first,r['a'][:-1,36])
        table[sc] = {}
        for q,name in enumerate(names):
            a,loss,d = (r[key][q] for key in ('a','loss','diff'))
            assert a.shape==(64,n) and ((a>=0)&(a<=3)).all()
            buys = a[:,:,None]==slots
            eq(buys.sum((0,2)),np.full(n,64))
            executed = np.where(buys,sensor,slots%2)
            eq(loss,(truth!=executed)*penalty)
            eq(d,(executed!=slots%2).any(2))
            if name=='rule':
                eq(a,empirical(loss,d,alpha,beta))
            elif name=='oracle':
                eq(a,2*s+v)
            elif name=='random':
                eq(a,tape['rand'][:,i//4])
            else:
                verify_policy(name,a,loss,d,log)
            for label,l,h in [('full',0,64),('post',36,64),('first',36,44),('late',48,64),('end',56,64)]:
                z = scores.loc[panel,sc,name,label]
                ok = a[l:h]==(2*s+v)[l:h]
                np.testing.assert_allclose([z.checks,z.loss,z.correct,z.price_ok,z.source_ok],
                    [h-l,loss[l:h].sum()/((h-l)*n),ok.mean(),(a[l:h]%2==v[l:h]).mean(),
                     (a[l:h]//2==s[l:h]).mean()])
            total += a.size
            table[sc][name] = (a,loss[36:].sum(),2*s+v)
    for k in range(8):
        row = crit.loc[panel,k]
        who = f'net_{k}'
        ok = []
        weight = {}
        for sc in scenes:
            a,_,goal = table[sc][who]
            ok.append((a[-8:]==goal[-8:]).mean()>=.65)
            weight[sc] = table[(sc,'g')][k,48:].mean((0,1))
            if sc in ('source','price'):
                def acc(tag,start):
                    picks = table[sc][tag+'_'+str(k)][0][start:]
                    return np.array([(picks//2==goal[start:]//2).mean(),(picks%2==goal[start:]%2).mean()])
                idx = int(sc=='price')
                ok.append(min(acc('net',56))>=.8)
                delta = np.stack([acc('net',36)-acc(tag,36) for tag in ('drop_s','drop_p')])
                use,harm = delta[idx,idx],-delta[1-idx,1-idx]
                ok += [use>=.02,harm<=.03,weight[sc][idx]-weight[sc][1-idx]>=.10]
                np.testing.assert_allclose([row[sc+'_gain'],row[sc+'_harm']],[use,harm],atol=1.e-12)
        for yes,no,idx in [('source','none',0),('full','price',0),('price','none',1),('full','source',1)]:
            delta = weight[yes]-weight[no]
            ok += [delta[idx]>=.10,abs(delta[1-idx])<=.10]
        def cost(name):
            return sum(table[sc][name][1] for sc in ('source','price'))/(2*28*n)
        ok += [cost(who)<min(cost(f'swap_{k}'),cost(f'common_{k}'),cost('zero')),
               cost(who)<=cost(f'old78_{k}')+.02]
        assert all(ok)==row.passed
        np.testing.assert_allclose(row.loss,cost(who))
    print(panel,'OK. Paired prefixes, budgets, forecasts, gates, histories, outcomes and criteria.')
print('Purchases',total,'cases',total*4,'series',total//64,'budget 64 in every series.')
