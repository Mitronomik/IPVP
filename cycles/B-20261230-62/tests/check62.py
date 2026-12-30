"""Numerical gradient, replay receipts, independent transition and probe checks."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train62 import ROOT,OLD,STORE,read,bank,TRAIN,HOLD,RUNS,filehash,load,reuse,np,sel
from decide62 import GROUPS,FREE,unpack
eq = np.testing.assert_array_equal


def gradcheck():
    x = reuse()
    w = sel.init(np.random.default_rng(5))
    args = [sel.tokens(*[v[:17] for v in x[:4]]),x[1][:17],x[4][:17],x[5][:17]]
    d,_ = sel.gradient(w,*args)
    checks = []
    for k in w:
        for idx in np.ndindex(w[k].shape):
            z = w[k][idx]
            w[k][idx] = z+1e-5
            l = sel.gradient(w,*args)[1]
            w[k][idx] = z-1e-5
            r = sel.gradient(w,*args)[1]
            w[k][idx] = z
            checks.append(abs((l-r)/2e-5-d[k][idx]))
    assert max(checks)<1e-7
    print('Numerical derivatives',len(checks),'max error',max(checks))


def independent(s,c,q,m):
    # A toggle originates one address earlier in linked mode.
    touch = np.where(c==2,s==(q[:,None]-m[:,None])%3,s==q[:,None])
    result = []
    for mask,row in zip(touch,c):
        flips,base = 0,0
        for op in row[mask][::-1]:
            if op!=2:
                base = int(op)
                break
            flips += 1
        result.append((base+flips)%2)
    return touch,np.array(result)


def probe(z,trial):
    length,j = trial
    x = (np.arange(length)+.5)/length
    mask = np.tanh(np.outer(x,z[:8])+z[8:16])@z[16:32].reshape(8,2)+z[-2:]>0
    return int(not mask.any(0).all())+2*int(mask[j].all())


def check():
    assert not set(TRAIN)&set(HOLD)
    for a,b in [('fit','replay'),('decide','decide_replay')]:
        assert (ROOT/f'audit/{a}.log').read_bytes()==(ROOT/f'audit/{b}.log').read_bytes()
    receipts = []
    for a in ('fit','decide','extra'):
        rows = (ROOT/f'audit/{a}.log').read_text().splitlines()
        for row in (rows[:1] if a=='extra' else rows):
            name,n,sha = row.split()
            file = STORE/(name+'.zip')
            assert filehash(file)==sha and len(read(file)[1])==int(n)
            receipts.append(file)
    assert sorted(receipts)==sorted(STORE.glob('*.zip'))
    print('Archive hashes and array counts',len(receipts))
    banks = {k:bank(k) for k in TRAIN+HOLD}
    cache = {}
    def code(k,o,p):
        if (k,o,p) not in cache:
            b = banks[k]
            cache[k,o,p] = probe(b['weights'][o],b['tests'][p])
        return cache[k,o,p]
    s,c,q,m,a,y = reuse()
    _,state = independent(s,c,q,m)
    for j in range(8):
        d = read(OLD/f'train_{j}.zip')[1]
        for i,k in enumerate(d['seeds']):
            t = i+4096*j
            pair = d['pairs'][i]
            assert k in TRAIN and int(code(k,pair[state[t]],pair[a[t]])>0)==y[t]
    print('Reused training outcomes',len(state))
    total = 0
    for run in RUNS:
        for t in (12,32,64):
            h,r = read(STORE/f'practice_{run}_{t}.zip')
            assert h['run']==run and set(r['ids'])<=set(TRAIN)
            _,active = independent(*[r[k] for k in ('s','c','q','m')])
            for i,k in enumerate(r['ids']):
                pair = r['pairs'][i]
                assert code(k,pair[active[i]],pair[r['a'][i]])==r['code'][i]
            total += len(active)
    print('New random single-route outcomes',total)
    trials = pd.read_csv(ROOT/'results/trials.csv.gz')
    lines = pd.read_csv(ROOT/'results/lines.csv').set_index(['line','group','run'])
    runs = [load(k) for k in RUNS]
    events,pairs,errors = 0,0,[]
    for key in HOLD:
        _,arrays = read(STORE/f'choices_{key}.zip')
        for tag in GROUPS:
            d = unpack(arrays,tag)
            s,c,q,m,p = [d[k] for k in ('s','c','q','m','p')]
            n,t = s.shape
            rows = trials[(trials.line==key)&(trials.group==tag)].sort_values('episode')
            eq(rows.episode,np.arange(n))
            touches,active = independent(s,c,q,m)
            eq(active,rows.active)
            for i,(pair,a) in enumerate(zip(p,active)):
                assert code(key,pair[a],pair[0])==rows.a_code.iat[i]
                assert code(key,pair[a],pair[1])==rows.b_code.iat[i]
            if tag not in FREE:
                for v in (s,q,m,p):
                    eq(v[::2],v[1::2])
                eq((c[::2]!=c[1::2]).sum(1),np.full(n//2,2))
                eq(active[::2],1-active[1::2])
                pairs += n//2
            if tag=='archive':
                eq(d['old'],read(OLD/f'decisions_{key}.zip')[1]['delay64_policy'])
            for i,run in enumerate(RUNS):
                w,router,_ = runs[i]
                z = np.unpackbits(d['mask'][i],axis=1,count=t).astype(bool)
                eq(z,w['g'].reshape(2,3,3,3)[m[:,None],q[:,None],s,c]>=0)
                eq(d['use'][i],d['value'][i,:,1]-d['value'][i,:,0]>.02)
                eq(d['policy'][i],np.where(d['use'][i],d['new'][i],d['old']))
                r = lines.loc[key,tag,run]
                assert r.cost==.2 and r.reads==r.trials==1
                assert r.tp==(z&touches).sum() and r.target==touches.sum()
                assert np.isclose(r.policy,(d['policy'][i]==active).mean())
                if tag not in FREE:
                    eq(d['swap'][i],d['policy'][i,np.arange(n)^1])
                for ix in np.flatnonzero(d['policy'][i]!=active):
                    errors.append((key,tag,run,ix,int(active[ix]),int(d['policy'][i,ix]),int(d['use'][i,ix])))
            events += n
    assert events==len(trials)
    print('Held-out rows',events,'pairs including repeated interventions',pairs,'policy decisions',events*len(runs))
    print('Policy errors (line, group, run, episode, correct, chosen, use_new)')
    for row in errors:
        print(*row)
    print('OK')


if __name__=='__main__':
    gradcheck()
    check()
