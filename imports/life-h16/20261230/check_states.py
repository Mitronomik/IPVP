"""Life-H16 audit of physical states. No Life-H16 model or policy imports.

Shares Life-H14's v02 warm-up, D0 world, initialization and gradient update.
Independently constructs recurrent growth, checks and bills both trials,
replays real decisions from the unmodified snapshot, and reads held-out
errors with a separate forward pass.
"""
from pathlib import Path
from copy import deepcopy
import hashlib
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/'life-h15'/'20261230'
if not OLD.is_dir():
    OLD = HERE.parent/'life15'
if hashlib.sha256((OLD/'life15.py').read_bytes()).hexdigest() != '5cf6e08214a9483235e59de0df293bc35c59df108097f3de3035c26143dea2ce':
    raise ValueError('H15 loader changed')
sys.path.insert(0,str(OLD))
import life15 as h
d0 = h.d0

PREFIX = ('000','010','100','001','111','111','010','100')
FUTURE = (0,0,0,1,1,0,1,1)
COUNTS = ((0,0),(1,0),(0,1),(1,1),(0,2))


def load(path):
    with np.load(path,allow_pickle=False) as z:
        result = dict(z)
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def pack(net):
    v = np.concatenate([a.ravel() for a in net.arrays()])
    assert net.n in (3,6,9,12,15)
    assert len(v)==net.n*(net.n+7)+2
    return np.pad(v,(0,332-len(v)))


def expand(net,rng):
    # Build exactly the same fresh candidate with no calls to RNN.grow.
    n = net.n
    enlarged = d0.RNN.new(n+3,rng)
    enlarged.A[:n,:] = net.A
    enlarged.B[:n,:] = np.pad(net.B,((0,0),(0,3)))
    enlarged.b[:n] = net.b
    enlarged.C[:] = np.pad(net.C,((0,0),(0,3)))
    enlarged.c[:] = net.c
    return enlarged


def forward(net,block):
    x,y = block
    hidden = np.zeros((net.n,len(x)))
    count = 0
    forecast = np.zeros_like(y)
    for t,frame in enumerate(x.transpose(1,0,2)):
        hidden = np.tanh(net.A @ frame.T + net.B @ hidden + net.b[:,None])
        count += int(np.count_nonzero(np.abs(hidden)>.8))
        forecast[:,t] = (net.C @ hidden).T + net.c
    return float(np.mean((forecast-y)**2)), count/(hidden.size*x.shape[1]), forecast


def error(net,block):
    return forward(net,block)[0]


def prefix(parent,rate,context,world,reserve):
    base = deepcopy(parent)
    features = [base.n,rate]
    for g,law in enumerate(context,1):
        block = world(g,10,48,int(law))
        check = tuple(a[24:36] for a in block)
        features.append(error(base,check))
        for _ in range(2):
            base.train(tuple(a[:24] for a in block),rate)
        current,saturation,_ = forward(base,check)
        features.extend((current,error(base,reserve),saturation))
    return base,features


def trial(base,candidate,rate,sample,check,archive):
    fixed,grow = deepcopy(base),deepcopy(candidate)
    before = error(fixed,check)
    cost = int(np.prod(check[0].shape[:2]))*(fixed.n**2+6*fixed.n)
    for net in (fixed,grow):
        for _ in range(2):
            cost += net.train(sample,rate)
        for block in (check,archive):
            cost += int(np.prod(block[0].shape[:2]))*(net.n**2+6*net.n)
    f,g = error(fixed,check),error(grow,check)
    u,v = error(fixed,archive),error(grow,archive)
    return [before,f,g,f-g,u,v,u-v],cost


def audit(root):
    if not __debug__:
        raise RuntimeError('Assertions required')
    root = Path(root)
    data = load(root/'test.npz')
    expected = [(s,k,s+1000) for s in range(163101,163105) for k in range(24)]
    np.testing.assert_array_equal(data['seeds'],expected)
    assert data['x'].shape==(96,8,14)
    assert data['obs'].shape==(96,8,3)
    assert data['probe'].shape==(96,8,2,7)
    assert data['trace'].shape==(96,8,8)
    for key in ('mac','steps','old','current'):
        assert data[key].shape==(96,8,5,2,6)
    max_gap = {k:0. for k in ('feature','snapshot','invariance','passive','trial','deployed','exam')}
    def compare(k,a,b):
        x,y = np.asarray(a),np.asarray(b)
        assert x.shape==y.shape
        gap = float(np.max(np.abs(x-y)))
        assert gap<=1.e-12,(k,gap)
        max_gap[k] = max(max_gap[k],gap)
    requests = np.zeros(2,dtype=int)
    rollout = np.zeros((5,2),dtype=int)
    training_steps = 0
    for i,(source,line,seed) in enumerate(expected):
        if i%12==0:
            saved = load(root/f'weights_{i:02}.npz')
            assert saved['snapshots'].shape==saved['deployed'].shape==(12,8,332)
        for a,b in [(4,5),(1,6),(2,7)]:
            np.testing.assert_array_equal(saved['snapshots'][i%12,a],saved['snapshots'][i%12,b])
        state = h.prev.training_start(source,line)
        parent,rate = state['model'],state['lr']
        def stream(t,key):
            return np.random.default_rng([seed,line,t,key])
        def world(t,key,n,law):
            return d0.world(stream(t,key),n,law)
        old_blocks = [d0.world(np.random.default_rng([source,line,g,10]),48,0) for g in (1,10,11,12)]
        reserve = tuple(np.concatenate([v[k][36:40] for v in old_blocks]) for k in range(2))
        u = parent.n*(parent.n+6)
        v = (parent.n+3)*(parent.n+9)
        budget = 7200*v
        for j,(past,future) in enumerate(zip(PREFIX,FUTURE)):
            base,x = prefix(parent,rate,past,world,reserve)
            compare('feature',x,data['x'][i,j])
            snapshot = pack(base)
            compare('snapshot',snapshot,saved['snapshots'][i%12,j])
            candidate = expand(base,stream(4,30))
            gap = np.abs(forward(base,reserve)[2]-forward(candidate,reserve)[2]).max()
            compare('invariance',gap,0.)
            compare('invariance',gap,data['invariance'][i,j])
            original = pack(candidate)
            obs = world(4,40,24,future)
            mse,sat,_ = forward(base,obs)
            compare('passive',[mse,sat,(obs[1]**2).mean()],data['obs'][i,j])
            fees = [0,240*u+24000]
            bills = []
            for slot,code in enumerate((50,60)):
                stats,fee = trial(base,candidate,rate,world(4,code,16,future),
                                  world(4,code+1,24,future),world(4,code+2,16,0))
                compare('trial',stats,data['probe'][i,j,slot])
                np.testing.assert_array_equal(pack(base),snapshot)
                np.testing.assert_array_equal(pack(candidate),original)
                bills.append(fee)
            assert bills[0]==bills[1]==1360*(u+v)+240*u
            fees += [bills[0],fees[1]+bills[0],sum(bills)]
            np.testing.assert_array_equal(fees,data['fees'][i,j])
            for step in range(6):
                overhead = np.array(fees) if not step else np.zeros(5,dtype=int)
                units = 1200*np.array([u,v])
                count = (budget-overhead[:,None])//units
                assert (count>0).all()
                paid = overhead[:,None]+units*count+(20000 if not step else 0)
                assert paid.max()<=3400000
                np.testing.assert_array_equal(count,data['steps'][i,j,:,:,step])
                np.testing.assert_array_equal(paid,data['mac'][i,j,:,:,step])
            trace = data['trace'][i,j,:3]
            start,stage,action = map(int,trace)
            np.testing.assert_array_equal(trace,[start,stage,action])
            assert (start,stage) in ((0,0),(1,1),(1,3),(2,2),(2,3),(2,4)) and action in (0,1)
            rollout[stage,action] += 1
            requests += COUNTS[stage]
            # Always start deployment from the pre-probe tensors. A leak
            # from either trial would generally invalidate the final weights.
            net = deepcopy(candidate if action else base)
            for s in range(6):
                t = 4+s
                paid = fees[stage] if s==0 else 0
                steps = (budget-paid)//(1200*net.n*(net.n+6))
                training_steps += steps
                raw = world(t,10,48,future)
                batch = tuple(b[np.r_[0:24,0:16]] for b in raw)
                for _ in range(steps):
                    paid += net.train(batch,rate)
                assert paid+(20000 if not s else 0)==data['mac'][i,j,stage,action,s]
                for label,key,law in [('current',20,future),('old',21,0)]:
                    compare('exam',error(net,world(t,key,96,law)),data[label][i,j,stage,action,s])
            compare('deployed',pack(net),saved['deployed'][i%12,j])
        if i%24==23:
            print('series',i//24+1,'24 lines verified',flush=True)
    print('96 independent warm-ups, 768 pre-decision states, 768 A, 1536 T replays')
    print('46080 potential steps and bills checked, 4608 actual generations,',training_steps,
          'deployment gradient updates, 9216 actual exam MSEs')
    print('Paid A and T counts:',requests.tolist(),'stage by action:',rollout.tolist())
    print('Maximum absolute gaps:',max_gap)
    print('PASS. D0 world, initialization, gradients and v02 warm-up shared. Tolerance 1e-12.')
    return True


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('python3 -B check_states.py LIFE_RESULTS')
    audit(sys.argv[1])
