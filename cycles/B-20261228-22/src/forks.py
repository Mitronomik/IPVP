"""22F. General one-tick networks, unrolled on new tasks without extracting a graph."""
import itertools,sys,hashlib
import numpy as np
from scipy.special import expit
from cohort import ROOT,POOL
from model import Adam,read,save,same
N=128
R=np.arange(N)
STATES=np.array(list(itertools.product([False,True],repeat=6)))
BUTTONS=STATES[::16,:2]
TAGS=['gate_deep','xor_deep','gate_linear','xor_linear','common_deep']

def combine(x,y,op,xor):
    return x^y if xor else np.where(op,x|y,x&y)

def step(x,order,neg,op,xor):
    a,b,c,z=order.T
    result=np.empty((len(x),x.shape[1],4),bool)
    result[R,:,a]=x[:,:,0]^neg[:,0:1]
    result[R,:,b]=x[:,:,1]^neg[:,1:2]
    result[R,:,c]=combine(x[R,:,2+a],x[R,:,2+b],op[:,None],xor)
    result[R,:,z]=x[R,:,2+c]^neg[:,2:3]
    return result

def generate(seed):
    rng=np.random.default_rng(seed+300000)
    order=rng.random((N,4)).argsort(1).astype('i1')
    neg=rng.random((N,3))<.5
    op=rng.random(N)<.5
    x=rng.random((N,128,6))<.5
    noise=rng.random((N,128,4))<.06
    joint=x[:,:,:1].repeat(6,2)
    a,b,c,z=order.T
    graph=np.zeros((N,6,4),bool)
    for i,j in [(0,a),(1,b),(2+a,c),(2+b,c),(2+c,z)]:
        graph[R,i,j]=True
    d=dict(order=order,op=op,neg=neg,x=x,common=joint,noise=noise,graph=graph)
    for k in ['gate','xor','common']:
        d[k+'_y']=step(joint if k=='common' else x,order,neg,op,k=='xor')^noise
    return d

def oracle(d,xor):
    # Enumerate four relevant error bits at t=1,1,2,3 for each button pair.
    p=np.zeros((N,4))
    a,b,c=d['neg'].T
    for noise in STATES[::4,:4]:
        i,j,k,l=noise
        first=BUTTONS[None,:,0]^a[:,None]^i
        second=BUTTONS[None,:,1]^b[:,None]^j
        z=combine(first,second,d['op'][:,None],xor)^k^c[:,None]^l
        p+=z*np.where(noise,.06,.94).prod()
    return p

def forward(m,x):
    v=(2.*x-1.)@m['w']+m['b']
    if 'u' in m:
        v=np.tanh(v)@m['u']+m['c']
    return expit(v)

def train(x,y,seed,deep):
    rng=np.random.default_rng(seed)
    h=12 if deep else 4
    m=dict(w=rng.normal(0.,.39,(len(x),6,h)),b=np.zeros((len(x),1,h)))
    if deep:
        m.update(u=rng.normal(0.,.29,(len(x),h,4)),c=np.zeros((len(x),1,4)))
    opt=Adam()
    x=2.*x-1.
    trace=[]
    for j in range(180):
        z=x@m['w']+m['b']
        if deep:
            mid=np.tanh(z)
            z=mid@m['u']+m['c']
        loss=(np.logaddexp(0.,z)-y*z).sum(2).mean(1)
        trace.append(loss+.001*sum((m[k]**2).sum((1,2)) for k in ['w','u'] if k in m))
        delta=(expit(z)-y)/x.shape[1]
        g={}
        if deep:
            g['u']=mid.transpose(0,2,1)@delta+.002*m['u']
            g['c']=delta.sum(1,keepdims=True)
            delta=(delta@m['u'].transpose(0,2,1))*(1-mid**2)
        g['w']=x.transpose(0,2,1)@delta+.002*m['w']
        g['b']=delta.sum(1,keepdims=True)
        opt.step(m,g,.055 if j<150 else .015)
    return m,np.array(trace)

def exam(m,target):
    x=np.zeros((len(target),4,6))
    x[:,:,:2]=BUTTONS
    tape=[]
    for _ in range(3):
        x[:,:,2:]=forward(m,x)
        tape.append(x[:,:,2:].copy())
    p=x[R,:,target+2]
    act=np.stack([p.argmin(1),p.argmax(1)],1).astype('i1')
    # Only after the choice, assess functional dependencies on the complete cube.
    cube=forward(m,np.broadcast_to(STATES,(len(target),64,6)))
    effects=np.stack([np.abs(cube-cube[:,np.arange(64)^(32>>j)]).mean(1) for j in range(6)],1)
    return dict(tape=np.array(tape),act=act,effects=effects)

def run(i,mode):
    assert 0<=i<len(POOL) and mode in ('fit','verify')
    info=POOL[i]
    seed=info['seed']
    path=ROOT/f'artifacts/forks_{seed}.zip'
    if mode=='fit':
        assert not path.exists()
    d=generate(seed)
    h=hashlib.sha256()
    for tag in TAGS:
        regime,net=tag.split('_')
        x=d['common'] if regime=='common' else d['x']
        m,trace=train(x,d[regime+'_y'],seed+300001,net=='deep')
        pred=exam(m,d['order'][:,3])
        for _,w in sorted(m.items()):
            h.update(w.tobytes())
        for name,val in dict(**m,**pred,loss=trace).items():
            d[tag+'_'+name]=val
    d['p_gate']=oracle(d,False)
    d['p_xor']=oracle(d,True)
    meta=dict(**info,weights=h.hexdigest(),schema=2)
    if mode=='fit':
        save(path,meta,d)
    saved,arrays=read(path)
    assert saved==meta
    same(d,arrays)
    print(i,seed,mode,'OK',h.hexdigest(),hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
