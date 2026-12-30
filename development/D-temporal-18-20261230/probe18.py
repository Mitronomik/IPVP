"""Re-run trials requested by Mask but not by Full from the saved pre-decision state."""
from pathlib import Path
from copy import deepcopy
import hashlib
import sys
import numpy as np


def check(root,cohort,d0):
    def load(name):
        with np.load(root/(name+'.npz'),allow_pickle=False) as z:
            return {k:z[k] for k in z.files}
    z,w = load(cohort),load('models')
    nets,x = load(cohort+'-weights'),load(cohort+'-signals')['context']
    full = z['modes'].tolist().index('full')
    acts = z['local_action']
    entered = z['local_valid'] & (acts[:,:,0,0]!=2) & (acts[:,:,1,0]==2)
    for i,t in zip(*np.where(entered),strict=True):
        seed,line = z['seeds'][i]
        n = int(z['log'][i,full,t,2])
        assert t>0 and n in (3,6)
        def rng(k):
            return np.random.default_rng([seed,line,t,k])
        def block(k,m,old=False):
            return d0.world(rng(k),m,0 if old else z['law'][i,t])
        before = nets['full'][i,t-1]
        net = d0.RNN.new(n,rng(0))
        offset = 0
        for array in net.arrays():
            array[:] = before[offset:offset+array.size].reshape(array.shape)
            offset += array.size
        assert not before[offset:].any()
        forks = [deepcopy(net),net.grow(3,rng(30),cap=12)]
        data,current,old = block(50,16),block(51,24),block(52,16,True)
        values = [net.loss(current)]
        for trial,steps in zip(forks,[5 if n==3 else 4,2],strict=True):
            for _ in range(steps):
                trial.train(data,.06)
            values.extend((trial.loss(current),trial.loss(old)))
        a = np.array(values)
        features = np.r_[x[i,full,t],10*a,100*(a[1:3]-a[3:])]
        hidden = np.tanh(features@w['terminal_a']+w['terminal_b'])
        act = int(np.argmax(hidden@w['terminal_c']+w['terminal_d']))
        assert act==acts[i,t,1,1]==z['panel_act'][i,t]
        selected = forks[act]
        for j,row in enumerate(z['local'][i,t,1]):
            batch = block(300+j,40)
            for _ in range(int(row[3])):
                selected.train(batch,.06)
            np.testing.assert_array_equal(row[:2],(selected.loss(block(400+j,96)),
                                                   selected.loss(block(500+j,96,True))))
    print(cohort,int(entered.sum()),'new masked trials verified through 4 deployed generations')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B probe18.py LIFE_RESULTS D0_SOURCE_DIR')
    source = Path(sys.argv[2])/'d0.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='ff052b1ec3a2fe27cdda53b441ca8f4cc045558daf0c3f457d81b1750c2919b0'
    sys.path.insert(0,str(source.parent))
    import d0
    for part in ('test','confirm'):
        check(Path(sys.argv[1]),part,d0)
