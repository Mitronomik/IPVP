"""Diagnostic variation of the optimizer target. Run from method/."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import task
from task import *
task.ARMS=ARMS=('E','V')
BETA=.06

class Entropy(Agent):
    def gradient(self,h,p,q,a,adv):
        delta=super().gradient(h,p,q,a,adv)
        if p.shape[1]==3:
            lp=np.log(np.maximum(p,1.e-30))
            self.penalty=BETA*(p*lp).sum()/len(h)
            grad=(BETA/len(h))*p*(lp-(p*lp).sum(axis=1,keepdims=True))
            self.g['V']+=h.T@grad
            self.g['v']+=grad.sum(0)
            delta+=grad@self.p['V'].T
        return delta
    def episode(self,x,eta,truth,price,coins,arm,fixed=None):
        assert arm=='E'
        choices,terminal,loss=super().episode(x,eta,truth,price,coins,'C',fixed)
        return choices,terminal,loss+float(self.penalty)

class Value(Agent):
    def pick(self,h,k,u):
        # A single uniform draw partitions the exploration interval into k equal parts.
        return np.where(u<EPS,np.minimum((u*k/EPS).astype(int),k-1),self.output(h)[:,:k].argmax(1))
    def episode(self,x,eta,truth,price,coins,arm,fixed=None):
        assert arm=='V'
        _,h,trace=self.forward(x,eta,True)
        n=len(h)
        act=self.pick(h,3,coins[0]) if fixed is None else fixed[0]
        rows=np.flatnonzero(act==2)
        final=act.copy()
        if len(rows):
            follow,cache=self.gru(x[:1,rows],h[rows],True)
            final[rows]=self.pick(follow,2,coins[1,rows]) if fixed is None else fixed[1][rows]
        balance=(final==truth).astype(self.dtype)
        balance[rows]-=price[rows]
        def regress(state,action,target):
            u=self.output(state)
            g=np.zeros_like(u)
            idx=np.arange(len(state)),action
            residual=u[idx]-target
            g[idx]=residual/n
            self.g['V']+=state.T@g
            self.g['v']+=g.sum(0)
            return g@self.p['V'].T,.5*np.sum(residual**2)/n
        self.zero()
        delta,loss=regress(h,act,balance)
        if len(rows):
            d2,l2=regress(follow,final[rows],balance[rows])
            delta[rows]+=self.back(d2,cache)
            loss+=l2
        self.back(delta,trace)
        return (act+4*final).astype('uint8'),np.rint(balance*20).astype('int8'),float(loss)

def fit(i):
    g=seed(i)
    rng=np.random.default_rng(g+11)
    team=[Entropy(g),Value(g)]
    out={}
    with zipfile.ZipFile(ROOT/f'artifacts/learn_{g}.zip') as src:
        items=get(src,'stimuli')
        digest=json.loads(src.read('metadata.json'))['noise_coins_sha256']
        for tag,obj in zip(ARMS,team):
            obj.snapshot(out,tag+'/0')
            for k,v in obj.p.items():assert np.array_equal(v,get(src,'C/0/'+k))
    log=np.zeros((len(ARMS),STEPS,BATCH),'uint8')
    balance=np.empty_like(log,dtype='int8')
    trace=np.empty((len(ARMS),STEPS))
    dig=hashlib.sha256()
    for j in range(STEPS):
        rec,z,c=sample(rng)
        assert np.array_equal(rec,items[j])
        dig.update(z.astype('<f4').tobytes());dig.update(c.astype('<f4').tobytes())
        trialdata=unpack(items[j],z)
        for k,(name,obj) in enumerate(zip(ARMS,team)):
            log[k,j],balance[k,j],trace[k,j]=obj.episode(*trialdata,c,name)
            obj.step()
            if j+1 in (STEPS//2,STEPS):obj.snapshot(out,name+'/'+str(j+1))
    assert dig.hexdigest()==digest
    out.update(stimuli=items,actions=log,terminal=balance,objective=trace)
    return out,digest

def run(i,mode):
    assert i in range(5,21) and mode in ('fit','verify')
    g=seed(i)
    path=Path(f'artifacts/learn_{g}.zip');test=Path(f'artifacts/trial_{g}.zip')
    start=time.monotonic()
    def verify(z,data):
        assert z.testzip() is None
        assert sorted(z.namelist())==sorted(['metadata.json']+[k+'.npy' for k in data])
        for k,v in data.items():
            ref=get(z,k)
            assert v.dtype==ref.dtype and v.shape==ref.shape and v.tobytes()==ref.tobytes(),(i,k)
    if mode=='fit':assert not path.exists() and not test.exists()
    data,digest=fit(i)
    if mode=='fit':
        record(path,dict(seed=g,arms=ARMS,index=i,train=g+11,steps=STEPS,batch=BATCH,epsilon=EPS,
            sigma=SIGMA[1:].tolist(),price=TRAIN_PRICE.tolist(),noise_coins_sha256=digest,
            entropy_E=BETA,seconds=time.monotonic()-start),data)
    with zipfile.ZipFile(path) as z:
        verify(z,data)
        assert json.loads(z.read('metadata.json'))['noise_coins_sha256']==digest
        obs=trial(i,z)
    with zipfile.ZipFile(ROOT/f'artifacts/trial_{g}.zip') as src:
        for k in ('code','noise'):assert np.array_equal(obs[k],get(src,k))
    if mode=='fit':
        record(test,dict(seed=g,index=i,env=g+21,arms=ARMS,sigma=SIGMA.tolist(),price=PRICE.tolist(),
            actions=['selected','direct','true_read','false_read'],main=[2,2],repeats=32),obs)
    with zipfile.ZipFile(test) as z:verify(z,obs)
    print(g,mode,'E,V exact array match; same initial weights, stimuli and random draws as C',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
