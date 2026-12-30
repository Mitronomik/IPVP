"""Reconstruct choices, interventions and losses independently of the trial loops."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train78 import np,STORE,B76,B77,OUT,read,sha
eq = np.testing.assert_array_equal
scenes = ['full','source','price','none']
n = 512
slots = np.arange(4)
i = np.arange(n)
t = np.arange(64)[:,None]
paths = [d/f'fit_{k}.zip' for d in (STORE,B77/'artifacts',B76/'artifacts') for k in range(8)]
models = [read(f)[1] for f in paths]
for k in range(8):
    meta = read(paths[k])[0]
    assert meta['previous']==sha(paths[k+8]) and meta['base']==sha(B76/'src/train76.py')
paths.append(STORE/'baseline.zip')
base = read(paths[-1])[1]
alpha,beta = base['best']
eq(base['scores'][base['scores'][:,2].argmin(),:2],[alpha,beta])
total = 0


def network(m,loss,diff,kind,forced):
    h = np.zeros((n,16))
    a = []
    intervene = kind in ('swap_s','swap_p','reset')
    for j in range(64):
        if j==16 and intervene:
            order = {'swap_s':[2,3,0,1],'swap_p':[1,0,3,2],'reset':[0,1,2,3]}[kind]
            h = h.reshape(128,4,16)[:,order].reshape(n,16)
            if kind=='reset':
                h *= 0.
        pick = (m['y'].T @ h.T+m['d'][:,None]).argmax(0)
        if intervene and 16<=j<36:
            pick = forced[j]
        a.append(pick)
        if kind=='freeze' and j>=36:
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


scores = pd.read_csv(OUT/'runs.csv').set_index(['panel','scene','who','window'])
crit = pd.read_csv(OUT/'criteria.csv').set_index(['panel','run'])
for j,panel in enumerate(['test','confirm']):
    rng = np.random.default_rng([7803,j])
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
        assert len(set(names))==len(r['a'])==59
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
                kind,k = name.rsplit('_',1)
                k = int(k)
                idx = k+{'old77':8,'old76':16}.get(kind,0)
                eq(a,network(models[idx],loss,d,kind,r['a'][names.index('net_'+str(k))]))
            for label,l,h in [('full',0,64),('initial',8,16),('middle',28,36),('post',36,64),
                              ('first',36,44),('adapt',48,56),('end',56,64)]:
                z = scores.loc[panel,sc,name,label]
                ok = a[l:h]==(2*s+v)[l:h]
                np.testing.assert_allclose([z.checks,z.loss,z.correct,z.old,z.price_ok,z.source_ok],
                    [h-l,loss[l:h].sum()/((h-l)*n),ok.mean(),(a[l:h]==starts).mean(),
                     (a[l:h]%2==v[l:h]).mean(),(a[l:h]//2==s[l:h]).mean()])
            total += a.size
            table[sc][name] = (a,loss[36:].sum(),2*s+v)
    for k in range(8):
        r = crit.loc[panel,k]
        who = 'net_'+str(k)
        a = table['full'][who][0]
        u0 = (a[8:16]==starts).sum(0)
        u1 = (a[28:36]==3-starts).sum(0)
        qualify = (u0>=5)&(u1>=5)
        joint = qualify.copy()
        ok = [u0.mean()>=4.8,u1.mean()>=4.8]
        mem = []
        shares = {}
        for sc in scenes:
            a,_,goal = table[sc][who]
            hit = (a[-8:]==goal[-8:]).sum(0)
            ok.append(hit.mean()>=5.2)
            shares[sc] = [(a[48:56]//2==first_s).mean(),(a[48:56]%2==first_p).mean()]
            if sc in ('source','price'):
                joint &= hit>=5
                ok += [(a[-8:]//2==goal[-8:]//2).mean()>=.8,(a[-8:]%2==goal[-8:]%2).mean()>=.8,
                       (a[-8:]==starts).mean()<=.15]
                def accuracy(tag):
                    plan = table[sc][tag+'_'+str(k)][0][36:44]
                    return np.array([(plan//2==goal[36:44]//2).mean(),(plan%2==goal[36:44]%2).mean()])
                changes = np.stack([accuracy('net')-accuracy(tag) for tag in ('swap_s','swap_p')])
                target = int(sc=='price')
                gain = changes[target,target]
                harm = -changes[1-target,1-target]
                mem += [gain>=.05,harm<=.03,abs(changes[0,1])<=.05,abs(changes[1,0])<=.05]
                np.testing.assert_allclose([r[sc+'_gain'],r[sc+'_harm']],[gain,harm],atol=1.e-12)
        for yes,no,idx in [('source','none',0),('full','price',0),('price','none',1),('full','source',1)]:
            delta = np.subtract(shares[yes],shares[no])
            ok += [delta[idx]>=.35,abs(delta[1-idx])<=.15]
        def cost(tag):
            return sum(table[sc][tag+'_'+str(k)][1] for sc in ('source','price'))
        ok += [qualify.mean()>=.3,joint.sum()>=.5*qualify.sum(),cost('net')<cost('freeze')]
        assert qualify.sum()==r.n and joint.sum()==r.success
        assert all(ok)==r.behavior and all(mem)==r.memory and all(ok+mem)==r.passed
    print(panel,'OK. Paired prefixes, budgets, policies, donors, losses and gates.')
print('Purchases',total,'cases',total*4,'series',total//64,'budget 64 in every series.')
