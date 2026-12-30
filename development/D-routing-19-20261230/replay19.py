"""Re-enact selected RNN paths from the original D0 primitive, without Life-H19 imports."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np


def load_d0(path):
    if sha256(path.read_bytes()).hexdigest()!='ff052b1ec3a2fe27cdda53b441ca8f4cc045558daf0c3f457d81b1750c2919b0':
        raise ValueError('Different D0 implementation')
    sys.path.insert(0,str(path.resolve().parent))
    import d0
    assert Path(d0.__file__).resolve()==path.resolve()
    return d0


def pack(net):
    flat=np.concatenate([x.ravel() for x in net.arrays()])
    return np.pad(flat,(0,230-len(flat)))


def unpack(d0,n,vec):
    sizes=[(n,4),(n,n),(2,n),(n,),(2,)]
    pieces=[]
    cursor=0
    for shape in sizes:
        size=int(np.prod(shape))
        pieces.append(vec[cursor:cursor+size].copy().reshape(shape))
        cursor+=size
    assert not vec[cursor:].any()
    return d0.RNN(*pieces)


def trial(d0,series,num,law,motor,log,panel,reset,initial,saved,signal):
    assert num<4
    def stream(t,key):
        return np.random.default_rng([series,num,t,key])

    width=3+3*(num%2)
    init=d0.RNN.new(width,stream(0,0))
    for j in range(12 if num<2 else 160):
        init.train(d0.world(stream(0,100+j),40,0),.06)
    np.testing.assert_array_equal(pack(init),initial)
    prior=initial
    total=0
    for t in range(4):
        arm,chosen,n,end=map(int,log[t,:4])
        assert width==n
        origin=unpack(d0,n,prior)

        def sample(key,size,old=False):
            x,y=d0.world(stream(t,key),size,0 if old else int(law[t]))
            if not old:
                for _ in range(int(motor[t])):
                    x[...,2],x[...,3]=x[...,3].copy(),-x[...,2].copy()
            return x,y

        # Regenerate current and old blocks, without using any archived losses.
        train=[sample(300+j,40) for j in range(4)]
        current=[sample(400+j,96) for j in range(4)]
        archive=[sample(500+j,96,True) for j in range(4)]
        inputs=sample(50,16)
        current_eval,old_eval=sample(51,24),sample(52,16,True)
        diagnostics=[origin.loss(current_eval)]
        for act in range(1+int(n<9)):
            base=origin.grow(3,stream(t,30),cap=9) if act else deepcopy(origin)
            updated=deepcopy(base)
            if n<9:
                for _ in range(2 if act else (5 if n==3 else 4)):
                    updated.train(inputs,.06)
                diagnostics.extend((updated.loss(current_eval),updated.loss(old_eval)))
            for branch in range(3 if n<9 else 1):
                # 0 direct, 1 paid with inherited updates, 2 paid without the updates.
                model=deepcopy(updated if branch==1 else base)
                fee=0 if branch==0 else {3:180000,6:367920}[n]
                expected=panel[t,branch,act] if branch<2 else reset[t,act]
                actual=[]
                for h in range(4):
                    extra=12000+fee if h==0 else 0
                    unit=1200*model.n*(model.n+6)
                    steps=(810000-extra)//unit
                    spent=sum(model.train(train[h],.06) for _ in range(steps))+extra
                    actual.append([model.loss(current[h]),model.loss(archive[h]),spent,steps])
                np.testing.assert_array_equal(actual,expected)
                if branch==int(arm==2) and chosen==act:
                    np.testing.assert_array_equal(pack(model),saved[t])
                total+=1
        np.testing.assert_array_equal(diagnostics if n<9 else np.zeros(5),signal[t])
        np.testing.assert_array_equal(pack(origin),prior)
        prior=saved[t]
        width=end
    return total


def replay(root,path):
    d0=load_d0(path)
    print('D0',sha256(path.read_bytes()).hexdigest())
    for name in ['test','confirm']:
        with np.load(root/(name+'.npz'),allow_pickle=False) as z, \
             np.load(root/(name+'-weights.npz'),allow_pickle=False) as weights, \
             np.load(root/(name+'-signals.npz'),allow_pickle=False) as signals:
            log=z['log'][:,z['modes'].tolist().index('full')]
            panel,reset,ids,law,motor=z['panel'],z['reset'],z['seeds'],z['law'],z['motor']
            start,full,observed=weights['start'],weights['full'],signals['panel_trial']
        total=lines=0
        for i,(series,num) in enumerate(ids):
            if num<4:
                total+=trial(d0,int(series),int(num),law[i],motor[i],log[i],panel[i],reset[i],
                             start[i],full[i],observed[i])
                lines+=1
        assert lines==16
        print(name,lines,'initial weights,',4*lines,'full states,',total,
              'paths and',4*total,'generation ledgers reproduced exactly',flush=True)


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B replay19.py LIFE_RESULTS D0_PY')
    replay(*map(Path,sys.argv[1:]))
