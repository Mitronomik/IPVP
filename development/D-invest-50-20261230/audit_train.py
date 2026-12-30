"""Check M receipts and update arithmetic from saved choices, including the masked input."""
from model import *
def verify(a,s,env,order):
    d=read(f'mask{a}{s}')
    w=operands(a,s)
    t=theta(s);m=np.zeros_like(t);v=m.copy()
    np.testing.assert_array_equal(t,d['path'][0])
    for b in TRAIN:
        h=np.zeros((128,12));prev=None
        draws=rng(482,s*1000+b).random((12,128))
        xx=[];ff=[];pp=[];aa=[];cc=[]
        for j,e in enumerate(env[b-1]):
            log=d['code'][b-1,j]
            h,x,o,l=observe(w,a,e%2,prev,h)
            np.testing.assert_array_equal(log%4,o+2*l)
            swap=order[b-1,j].astype(bool)
            x[:,:12]=0
            x[swap,16],x[swap,17]=x[swap,17].copy(),x[swap,16].copy()
            prob,hidden=gate(t,x)
            sel=(log//4%2)^swap
            np.testing.assert_array_equal(sel,prob>draws[j])
            act=np.where(sel^swap,l,o)
            r=2*(log//8)-1
            np.testing.assert_array_equal(r>0,(act==(e>>1&1))|(e>>2&1).astype(bool))
            prev=(e%2,act^(e%2),r)
            aa.append((r-.5)*(l!=o))
            xx.append(x);ff.append(hidden);pp.append(prob);cc.append(sel)
        X,F,P,C,A=[np.vstack(rows) for rows in (xx,ff,pp,cc,aa)]
        delta=((C-P)*A).ravel()/1536
        dh=delta[:,None]*t[304:320]*(1-F*F)
        g=np.concatenate([(X.T@dh).flatten(),dh.sum(axis=0),F.T@delta,[delta.sum()]])
        m=.9*m+.1*g;v=.999*v+.001*g**2
        t+=.005*(m/(1-.9**b))/(np.sqrt(v/(1-.999**b))+1e-8)
        assert np.all(t[:192]==d['path'][0,:192])
        assert hashlib.sha256(t.tobytes()).digest()==d['digest'][b-1].tobytes(),(a,s,b)
        if b%8==0:np.testing.assert_array_equal(t,d['path'][b//8])
    np.testing.assert_array_equal(m,d['m']);np.testing.assert_array_equal(v,d['v'])
    print(a,s,'all 384 receipts and choice / payoff histories verified',flush=True)
if __name__=='__main__':
    check()
    env=read('train')['env'];order=read('order')['bits']
    for a,s in itertools.product(ARMS,SEEDS):verify(a,s,env,order)
