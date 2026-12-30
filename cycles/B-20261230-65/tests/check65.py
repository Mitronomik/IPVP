"""Reconstruct trial outcomes and re-run exported policies independently of training."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train65 import (RUNS,STORE,ROOT,HOLD,TRAIN,LAWS,OP,PRICE,get_codec,refit,bank,
                     filehash,read,sub,net,np,ProcessPoolExecutor)
from decide65 import GROUPS
from runtime65 import Revised
eq = np.testing.assert_array_equal


def independent(e):
    m,s,w,c = e//18,e//6%3,e//3%2,e%3
    pos = np.arange(e.shape[1])
    codes = {name:[] for name in ('same','first','last')}
    for q in range(3):
        origin = (q-m*(c==2))%3
        touch = (origin==s)|((w==1)&((origin-1)%3==s))
        last = np.where(touch&(c<2),pos,-1).max(1)
        flips = ((pos>last[:,None])&touch&(c==2)).sum(1)
        initial = np.broadcast_to(np.arange(2),(len(e),2))
        value = c[np.arange(len(e)),last]
        codes['same'].append((np.where(last[:,None]<0,initial,value[:,None])+flips[:,None])%2)
        for key,x in [('first',np.where(touch,pos,e.shape[1]).min(1)),
                      ('last',np.where(touch,pos,-1).max(1))]:
            uses = ((pos==x[:,None])&(c==2)).any(1)
            codes[key].append(np.where(touch.any(1)[:,None],uses[:,None],initial))
    data = {k:np.stack(v,axis=1) for k,v in codes.items()}
    data['invert'] = 1-data['same']
    return data


def response(z,trial):
    length,j = trial
    x = (np.arange(length)+.5)/length
    mask = np.tanh(np.outer(x,z[:8])+z[8:16])@z[16:32].reshape(8,2)+z[-2:]>0
    return int(not mask.any(0).all())+2*int(mask[j].all())


def check_training(k):
    banks = {s:bank(s) for s in TRAIN}
    count = 0
    for law in LAWS:
        h,d = read(STORE/f'fit_{k}_{law}.zip')
        assert h['law']==law and h['seed']==k
        log = sub(d,'trial')
        assert ('best' in d)==(d['read_hits'][0]<.90*2048)
        reader,codec = sub(d,'reader'),get_codec(d)
        route = d['route']
        eq(np.bincount(route),np.full(2+int(codec is not None),1024))
        for label in ('value','sham'):
            n = len(d[label+'_p'])
            score = net.value(np.ones((1,1)),n,sub(d,label))[0]
            eq(score,d[label+'_p'])
            assert (score-PRICE[:n]).argmax()==d[label+'_choice'][0]
        if codec:
            eq(d['best'],sorted(d['results'],key=lambda x:(-x[2],x[0],x[1]))[0])
        for stage in ('read','audit','one','two','valid','route'):
            data = sub(log,stage)
            if not data:
                assert codec is None and stage in ('one','two','valid')
                continue
            e,q,s,a = [data[t] for t in ('e','q','s','a')]
            ix = np.arange(len(e)),q,s
            effects = independent(e)
            value = data['coin'] if law=='noise' else effects[law][ix]
            assert set(data['ids'])<=set(TRAIN)
            for i,seed in enumerate(data['ids']):
                b = banks[seed]
                obj,trial = data['pairs'][i,value[i]],data['pairs'][i,a[i]]
                assert response(b['weights'][obj],b['tests'][trial])==data['code'][i]
            if stage=='audit':
                assert (refit(reader,data['byte'],q,s)==value).sum()==d['read_hits'][0]
            if stage=='route':
                opts = [effects['same'][ix],refit(reader,data['byte'],q,s)]
                if codec:
                    opts.append(codec.decode(codec.stream(e))[ix])
                eq(np.column_stack(opts)[np.arange(len(e)),route],a)
            count += len(e)
    return count


def replay(mem,e):
    # Scalar runtime primitives and transitions, vectorized across histories.
    const = [mem.event(i) for i in range(36)]
    def fold(column,n):
        initial = np.array([b[column] for b in const])
        inputs = [bytes([j]) if column==0 and mem.width==1 else
                  bytes([j,0]) if column==0 else bytes([0,j]) for j in range(n)]
        join = np.array([[mem.merge(a,b)[column] for b in inputs] for a in inputs])
        z = initial[e[:,0]]
        for x in e[:,1:].T:
            z = join[z,initial[x]]
        return z
    old = fold(0,64)
    if mem.width==1:
        return [bytes([x]) for x in old]
    return [bytes([x,y]) for x,y in zip(old,fold(1,mem.k**3))]


def validate_line(line):
    b = bank(line)
    _,archive = read(STORE/f'choices_{line}.zip')
    rows = pd.read_csv(ROOT/'results/trials.csv.gz')
    rows = rows[rows.line==line]
    histories,tests = 0,0
    for tag in GROUPS:
        case = sub(archive,tag)
        e,q,s,p = [case[k] for k in ('e','q','s','pairs')]
        histories += len(e)
        if tag in ('first','last'):
            eq(e[::2,37:],e[1::2,37:])
            eq(q[::2],q[1::2])
            eq(s[::2],s[1::2])
            eq(p[::2],p[1::2])
            eq(e[::2,0]//18,e[1::2,0]//18)
        if tag=='empty':
            def touched(x):
                dst = (x//6%3+(x//18)*(x%3==2))%3
                return ((q[:,None]-dst)%3)<=((x//3)%2)
            assert not touched(e).any() and touched(case['tail'])[:,0].all()
        before = {}
        for step,label in enumerate(('pre','post') if 'tail' in case else ('pre',)):
            x = np.c_[e,case['tail']] if step else e
            y = independent(x)
            if 'coin' in case:
                y['noise'] = case['coin'][step]
            rec = sub(archive,tag+'_'+label)
            eq(y['same'],rec['keep'])
            table = rows[(rows.group==tag)&(rows.stage==label)]
            eq(table.legacy,rec['byte'][:,0])
            eq(table.episode,np.arange(len(e)))
            actual = [[[response(b['weights'][i],b['tests'][j]) for j in pair] for i in pair] for pair in p]
            eq(np.array(actual).reshape(-1,4),table[['aa','ab','ba','bb']].to_numpy())
            if tag in ('first','last'):
                eq(rec['byte'][::2],rec['byte'][1::2])
                want = y[tag][np.arange(len(e)),q,s]
                eq(want[::2],1-want[1::2])
            for law in ((tag,) if tag in ('first','last') else LAWS):
                eq(y[law].reshape(len(e),6)@(2**np.arange(6)),table[law])
                for k in RUNS:
                    mem = Revised(k,law)
                    part = sub(archive,f'{tag}_{law}_{k}_{label}')
                    blobs = replay(mem,x)
                    if step:
                        merged = [mem.merge(a,b) for a,b in zip(before[k,law],replay(mem,case['tail']))]
                        assert merged==blobs
                    else:
                        before[k,law] = blobs
                    eq([v[0] for v in blobs],rec['byte'][:,0])
                    if mem.width==2:
                        eq([v[1] for v in blobs],part['aux'][:,0])
                        if tag in ('first','last'):
                            swapped = [bytes([v[0],blobs[i^1][1]]) for i,v in enumerate(blobs)]
                            eq([mem.query(v,int(j),int(z)) for v,j,z in zip(swapped,q,s)],
                               part['swap'][np.arange(len(e)),q,s])
                    choice = np.asarray([[[mem.query(v,j,z) for z in range(2)] for j in range(3)] for v in blobs])
                    eq(choice,part['agent'])
                    tests += choice.size
    return histories,tests


if __name__=='__main__':
    assert set(TRAIN).isdisjoint(HOLD)
    files = []
    for a,b in [('fit','replay'),('decide','decide_replay')]:
        log = ROOT/f'audit/{a}.log'
        assert log.read_bytes()==(ROOT/f'audit/{b}.log').read_bytes()
        for row in log.read_text().splitlines():
            tag,n,sha = row.split()
            p = STORE/(tag+'.zip')
            assert filehash(p)==sha and len(read(p)[1])==int(n)
            files.append(p)
    assert sorted(files)==sorted(STORE.glob('*.zip'))
    print('Replay receipts and archive hashes',len(files),flush=True)
    with ProcessPoolExecutor(5) as pool:
        print('Adaptation trials checked',sum(pool.map(check_training,RUNS)),flush=True)
        counts = list(pool.map(validate_line,HOLD))
    print('Unique test rows and checked outputs across alternatives',np.sum(counts,axis=0))
    print('Independent event and weight checks, serialized runtime, merges and swaps OK')
