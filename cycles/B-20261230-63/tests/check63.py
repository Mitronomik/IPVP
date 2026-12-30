"""Independent reverse replay, weight probes, payload and compressed rule validation."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train63 import (TRAIN,HOLD,STORE,ROOT,RUNS,READER,read,bank,net,feature,EVENT,
                     np,filehash,sel,ProcessPoolExecutor,policy)
from decide63 import unpack,GROUPS,answer
from compact63 import export,one_pass
eq = np.testing.assert_array_equal


def reverse(e):
    # Decode the event bytes directly. Check whether each destination could have
    # originated from the first or the second source of a broadcast.
    c = e%3
    shift = (e//18)*(c==2)
    src = (e//6)%3
    b = (e//3)%2
    pos = np.arange(e.shape[1])
    out,mask,all_touches = [],[],[]
    for j in range(3):
        origin = (j-shift)%3
        touch = (origin==src)|((b==1)&(src==(origin-1)%3))
        last = np.where(touch&(c<2),pos,-1).max(1)
        active = touch&(pos>=last[:,None])
        mask.append(active)
        all_touches.append(touch)
        out.append((active&(c>0)).sum(1)%2)
    return np.stack(out,1),np.stack(mask,2),np.stack(all_touches,2)


def response(z,trial):
    length,j = trial
    x = (np.arange(length)+.5)/length
    mask = np.tanh(np.outer(x,z[:8])+z[8:16])@z[16:32].reshape(8,2)+z[-2:]>0
    return int(not mask.any(0).all())+2*int(mask[j].all())


def check_training(k):
    banks = {s:bank(s) for s in TRAIN}
    meta,model = read(STORE/f'model_{k}.zip')
    for tag in ('main','sham'):
        w = {name[len(tag)+1:]:v for name,v in model.items() if name.startswith(tag+'_')}
        grid = feature(np.repeat(EVENT,3),np.tile(np.arange(3),36))
        eq(net.value(grid,2,w).reshape(36,3,2),model[tag])
    total = 0
    for part in range(2):
        h,d = read(STORE/f'learn_{k}_{part}.zip')
        assert h==meta and set(d['ids'])<=set(TRAIN)
        e,q = d['e'],d['q']
        states,_,touch = reverse(e)
        ix = np.arange(len(e))
        valid = touch[ix,:,q]&((d['erase'][:,None]==0)|(np.arange(12)>=d['t'][:,None]))
        eq(sel.act(READER,e%3,valid),d['choice'])
        for i,s in enumerate(d['ids']):
            b = banks[s]
            o,trial = d['pairs'][i,states[i,q[i]]],d['pairs'][i,d['choice'][i]]
            assert response(b['weights'][o],b['tests'][trial])==d['code'][i]
        total += len(e)
    return total


def check_test(line):
    b = bank(line)
    rows = pd.read_csv(ROOT/'results/trials.csv.gz')
    rows = rows[rows.line==line]
    _,data = read(STORE/f'choices_{line}.zip')
    count,partial = 0,0
    for tag in GROUPS:
        d = unpack(data,tag)
        e = d['events']
        n,t = e.shape
        idx = np.arange(n)
        state,live,touch = reverse(e)
        sub = rows[rows.group==tag]
        eq(state,sub.state.to_numpy().reshape(n,3))
        eq(sub.queried.to_numpy().reshape(n,3).argmax(1),d['query'])
        for i,pair in enumerate(d['pairs']):
            for j,obj in enumerate(pair[state[i]]):
                for a,key in enumerate(('a_code','b_code')):
                    z = b['weights'][obj]
                    assert response(z,b['tests'][pair[a]])==sub[key].iat[i*3+j]
        if tag=='partial':
            a = (e[:,0]//6)%3
            sec = (a+1)%3
            eq(e[::2,1:],e[1::2,1:])
            assert ((e[::2,0]%3)+(e[1::2,0]%3)==1).all()
            assert (touch[idx,:,a].sum(1)==2).all() and (touch[idx,:,sec].sum(1)==2).all()
            assert touch[idx,32,a].all() and touch[idx,47,sec].all()
            assert (e[:,32]%3<2).all() and (e[:,47]%3==2).all()
            assert not live[idx,0,a].any() and live[idx,0,sec].all()
            partial += n//2
        if tag=='switches':
            assert (e[:,0]%3<2).all() and (e[:,1:]%3==2).all()
        # Independent reconstruction by backward search for the latest load.
        expected = []
        for i in idx:
            commands = [(e[i,v]%3).tobytes() for v in live[i].T]
            expected.append(b''.join(len(v).to_bytes(2,'little') for v in commands)+b''.join(commands))
        saved = {}
        for j,k in enumerate(RUNS):
            rule = export(k)
            assert len(rule)==14
            if rule not in saved:
                saved[rule] = list(zip(*(one_pass(rule,iter(row)) for row in e)))
            blobs,totals,peaks = saved[rule]
            assert list(blobs)==expected
            eq(d['total'+str(j)],totals)
            eq(d['peak'+str(j)],peaks)
            eq(d['size'+str(j)],list(map(len,blobs)))
            assert d['payload'+str(j)].tobytes()==b''.join(blobs)
            eq(answer(blobs),d['agent'+str(j)])
            eq(d['agent'+str(j)],state)
            eq(d['agent'+str(j)],d['full'])
        count += n
    return count,partial


if __name__=='__main__':
    assert set(TRAIN).isdisjoint(HOLD)
    seen = []
    for name in ('fit','decide'):
        other = 'replay' if name=='fit' else 'decide_replay'
        log = ROOT/'audit'/f'{name}.log'
        assert log.read_bytes()==(ROOT/'audit'/f'{other}.log').read_bytes()
        for row in log.read_text().splitlines():
            tag,num,sha = row.split()
            p = STORE/f'{tag}.zip'
            assert filehash(p)==sha and len(read(p)[1])==int(num)
            seen.append(p)
    assert sorted(seen)==sorted(STORE.glob('*.zip'))
    print('Replay receipts and archive hashes',len(seen),flush=True)
    with ProcessPoolExecutor(5) as pool:
        print('Randomized training outcomes checked',sum(pool.map(check_training,RUNS)),flush=True)
        checks = list(pool.map(check_test,HOLD))
    count,pairs = np.sum(checks,axis=0)
    print('Histories',count,'paired partial overwrites',pairs,'possible test queries',3*count)
    for k in RUNS:
        print('run',k,'packed policy',export(k).hex())
    print('All payloads, peaks, sums, reader predictions and physical outcomes verified')
