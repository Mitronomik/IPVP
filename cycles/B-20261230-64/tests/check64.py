"""Cross-check sealed archives using independent effects and a discrete-only runtime."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train64 import (ROOT,PARENT,STORE,RUNS,TRAIN,HOLD,LENGTHS,read,bank,filehash,nn,
                     validation,examples,key,np,ProcessPoolExecutor)
from decide64 import unpack,GROUPS
from runtime64 import Memory
eq = np.testing.assert_array_equal


def effects(e):
    m,s,w,c = e//18,e//6%3,e//3%2,e%3
    out = []
    pos = np.arange(e.shape[1])
    for q in range(3):
        origin = (q-m*(c==2))%3
        touch = (origin==s)|((w==1)&((origin-1)%3==s))
        last = np.where(touch&(c<2),pos,-1).max(1)
        flips = ((pos>last[:,None])&touch&(c==2)).sum(1)
        value = c[np.arange(len(e)),last]
        out.append(np.stack([(np.where(last<0,b,value)+flips)%2 for b in range(2)],1))
    return np.stack(out,1)


def probe(z,trial):
    length,j = trial
    x = (np.arange(length)+.5)/length
    mask = np.tanh(np.outer(x,z[:8])+z[8:16])@z[16:32].reshape(8,2)+z[-2:]>0
    return int(not mask.any(0).all())+2*int(mask[j].all())


def check_learning(k):
    banks = {s:bank(s) for s in TRAIN}
    meta,d = read(STORE/f'learn_{k}.zip')
    h,w = read(STORE/f'model_{k}.zip')
    assert h==meta
    n = 0
    for t in LENGTHS+[16]:
        tag = f't{t}_'
        r = {name[len(tag):]:v for name,v in d.items() if name.startswith(tag)}
        a = effects(r['e'])[np.arange(len(r['e'])),r['q'],r['start']]
        for i,s in enumerate(r['ids']):
            b = banks[s]
            pair = r['pairs'][i]
            assert probe(b['weights'][pair[a[i]]],b['tests'][pair[r['a'][i]]])==r['code'][i]
        n += len(a)
    for width,restart,hits in w['results']:
        net = {v:w[key(width,restart)+v] for v in ('input','join','head')}
        assert validation(net,examples(r))==hits
    eq(w['best'],sorted(w['results'],key=lambda x:(-x[2],x[0],x[1]))[0])
    return n


def tables(k):
    mem = Memory(k)
    inputs = np.array([mem.event(e) for e in range(36)])
    merges = np.array([[mem.merge(i,j) for j in range(64)] for i in range(64)])
    answers = np.array([[[mem.query(i,s,b) for b in range(2)] for s in range(3)] for i in range(64)])
    return inputs,merges,answers


def check_line(line):
    b = bank(line)
    _,old = read(PARENT/'artifacts'/f'choices_{line}.zip')
    _,d = read(STORE/f'choices_{line}.zip')
    mems = [tables(k) for k in RUNS]
    probes = {}
    cnt = 0
    rows = pd.read_csv(ROOT/'results/trials.csv.gz')
    rows = rows[rows.line==line]
    for tag in GROUPS:
        h = unpack(d,tag)
        e,t = h['e'],h['tail']
        n = len(e)
        if tag=='archive':
            eq(e,old['switches__events'])
            eq(h['prior_before'][:,:,0],old['switches__agent0'])
        if tag.startswith('toggle') or tag=='redirect':
            assert (e%3==2).all() and (e//3%2==0).all()
        assert (t[:,:-1]%3==2).all() and (t[:,-1]%3!=2).all()
        subset = rows[rows.group==tag]
        eq(subset.asked.to_numpy().reshape(n,6).argmax(1),2*h['query']+h['start'])
        pre,post = effects(e),effects(np.c_[e,t])
        matrix = []
        for pair in h['pairs']:
            u,v = pair
            if (u,v) not in probes:
                probes[u,v] = [[probe(b['weights'][a],b['tests'][r]) for r in pair] for a in pair]
            matrix.append(probes[u,v])
        for label,target in [('pre',pre),('post',post)]:
            physical = np.asarray(matrix)[np.arange(n)[:,None,None],target]
            eq(physical,subset[[label+'_a',label+'_b']].to_numpy().reshape(n,3,2,2))
            eq((physical>0).sum(-1),np.ones_like(target))
            eq((physical>0).argmax(-1),target)
        for i,(base,join,head) in enumerate(mems):
            def streaming(x):
                z = base[x[:,0]]
                for a in x[:,1:].T:
                    z = join[z,base[a]]
                return z
            parts = np.column_stack([streaming(u) for u in np.split(e,4,axis=1)])
            eq(parts,h['parts'+str(i)][:,:,0])
            rec = parts[:,0]
            for part in parts[:,1:].T:
                rec = join[rec,part]
            eq(rec,h['main_blob'+str(i)][:,0])
            eq(head[rec],h['main'][i])
            eq(head[rec],pre)
            new = join[rec,streaming(t)]
            eq(new,h['continued_blob'+str(i)][:,0])
            eq(head[new],h['continued'][i])
            eq(head[new],post)
        cnt += n
    return cnt


if __name__=='__main__':
    assert set(TRAIN).isdisjoint(HOLD)
    files = []
    for a,b in [('fit','replay'),('decide','decide_replay')]:
        log = ROOT/f'audit/{a}.log'
        assert log.read_bytes()==(ROOT/f'audit/{b}.log').read_bytes()
        for row in log.read_text().splitlines():
            tag,n,sha = row.split()
            p = STORE/f'{tag}.zip'
            assert filehash(p)==sha and len(read(p)[1])==int(n)
            files.append(p)
    assert sorted(files)==sorted(STORE.glob('*.zip'))
    print('Archive hashes and replay receipts:',len(files),flush=True)
    with ProcessPoolExecutor(5) as pool:
        print('Training and validation outcomes:',sum(pool.map(check_learning,RUNS)),flush=True)
        n = sum(pool.map(check_line,HOLD))
    print('Histories:',n,'response contexts for one model, both times:',12*n)
    print('All block codes, compositions, continuations and physical trials independently verified')
