"""Rebuild every executed trajectory from the recorded actions, using only D0."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/'life-02'/'20261229'
if not OLD.is_dir():
    OLD = HERE.parents[1]/'Life02'
BASE = OLD/'D-open'/'development'/'D-20261228-01'
if hashlib.sha256((BASE/'d0.py').read_bytes()).hexdigest()!='ff052b1ec3a2fe27cdda53b441ca8f4cc045558daf0c3f457d81b1750c2919b0':
    raise ValueError('Unexpected D0')
sys.path.insert(0,str(BASE))
import d0


def packed(net):
    out = np.zeros(230)
    out[:net.params] = np.hstack([a.flatten() for a in net.arrays()])
    return out


def evaluate(net,data):
    x,y = data
    h = np.zeros((len(x),len(net.b)))
    pred,sat = [],0
    for z in np.moveaxis(x,1,0):
        h = np.tanh(z @ net.A.T+h @ net.B.T+net.b)
        pred.append(h @ net.C.T+net.c)
        sat += (abs(h)>.8).sum()
    return np.square(np.stack(pred,1)-y).mean(),sat/(len(x)*len(pred)*net.n)


def replay(row):
    seed,num = row['seeds']
    def r(t,key):
        return np.random.default_rng([seed,num,t,key])
    def data(t,key,size,law=0):
        return d0.world(r(t,key),size,law)
    base = d0.RNN.new(3 if num%2==0 else 6,r(0,0))
    for j in range(100,112):
        base.train(data(0,j,40),.06)
    assert np.array_equal(packed(base),row['start'])
    training = 'events' in row
    events = row['events'][None] if training else row['log']
    probes = row['trial'][None] if training else row['trial']
    keys = row['features'][None] if training else row['features']
    check = []
    steps = count = 0
    for m,events_m in enumerate(events):
        net = deepcopy(base)
        for t,event in enumerate(events_m):
            law = row['law'][t]
            width,after,arm,act,write = event[:5].astype(int)
            assert net.n==width
            bill = 120000
            for j in range(row['gap'][t]):
                bill += net.train(data(t,70+j,40,row['law'][t-1]),.06)
                steps += 1
            sense,old = data(t,11,12,law),data(t,12,8)
            pre,sat = evaluate(net,sense)
            pre_old = evaluate(net,old)[0]
            key = [width/12,10*pre,10*pre_old,sat,5*np.mean(sense[1]**2)]
            check.extend(np.abs(keys[m,t,:5]-key))
            if arm:
                candidate = d0.RNN.new(width+3,r(t,30))
                candidate.A[:width] = net.A
                candidate.B[:width,:width] = net.B
                candidate.B[:width,width:] = 0
                candidate.b[:width] = net.b
                candidate.C[:,:width] = net.C
                candidate.C[:,width:] = 0
                candidate.c[:] = net.c
                check.append(abs(evaluate(candidate,sense)[0]-pre))
            if arm==2:
                count += 1
                batch = data(t,50,16,law)
                current,past = data(t,51,24,law),data(t,52,16)
                signals = [evaluate(net,current)[0]]
                bill += d0.forecast_macs(net,current)
                copies = [deepcopy(net),deepcopy(candidate)]
                for temp in copies:
                    for _ in range(2):
                        bill += temp.train(batch,.06)
                        steps += 1
                    bill += d0.forecast_macs(temp,current)+d0.forecast_macs(temp,past)
                    signals.extend([evaluate(temp,current)[0],evaluate(temp,past)[0]])
                check.extend(np.abs(probes[m,t]-signals))
                assert act==int(.8*(signals[1]-signals[3])+.2*(signals[2]-signals[4])>0)
                net = ([net,candidate] if m==1 else copies)[act]
            else:
                assert arm==act and not probes[m,t].any()
                if act:
                    net = candidate
            assert net.n==after
            batch = data(t,10,40,law)
            for _ in range(int(event[-4])):
                bill += net.train(batch,.06)
                steps += 1
            bill += int(event[-1])
            assert bill==event[-5]
            updated = .8*evaluate(net,sense)[0]+.2*evaluate(net,old)[0]
            feedback = .8*pre+.2*pre_old-updated-5.e-10*(bill-8000*write)
            check.append(abs(event[7]-feedback))
            state = packed(net)
            if training:
                assert np.array_equal(state,row['weights'][t])
            else:
                assert hashlib.sha256(state.tobytes()).digest()==row['hashes'][m,t].tobytes()
                if m==0:
                    assert np.array_equal(state,row['full'][t])
                check.extend([abs(event[9]-evaluate(net,data(t,20,96,law))[0]),
                              abs(event[10]-evaluate(net,data(t,21,96))[0])])
    error = np.max(check)
    assert error<1.e-12
    return len(events)*5,steps,count,error


def main(root):
    if not __debug__:
        raise ValueError('Enable assertions')
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name in ('train','test','confirm'):
            d = {}
            for suffix in (['','-weights'] if name=='train' else ['','-weights','-signals']):
                with np.load(root/(name+suffix+'.npz'),allow_pickle=False) as archive:
                    d.update(dict(archive))
            rows = [{k:v[i] for k,v in d.items()} for i in range(len(d['seeds']))]
            results = np.array(list(pool.map(replay,rows,chunksize=4)))
            print(name,len(rows),'lines, decisions / updates including probes and gaps / trials',
                  results[:,:3].sum(0).astype(int).tolist(),'max discrepancy',results[:,3].max(),flush=True)
    print('All state hashes, full path snapshots and training states reproduced. D0 world and gradients shared.')


if __name__=='__main__':
    main(Path(sys.argv[1]))
