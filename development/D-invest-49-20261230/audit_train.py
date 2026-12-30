"""Reconstruct Adam state solely for checking the recorded choices and receipts."""
from model import *
def verify(a,s,env):
    d=read(f'mix{a}{s}')
    w=operands(a,s)
    t=np.stack([theta(s),theta(s)])
    np.testing.assert_array_equal(t,d['path'][0]);m=np.zeros_like(t);v=m.copy()
    for b in TRAIN:
        h=np.zeros((256,12));prev=None
        draws=rng(482,s*1000+b).random((12,128))
        xx=[];ff=[];pp=[];aa=[];cc=[]
        for j,e in enumerate(env[b-1]):
            z=np.tile(e,2)
            log=d['code'][b-1,:,j].ravel()
            h,x,o,l=observe(w,a,z%2,prev,h)
            np.testing.assert_array_equal(log%4,o+2*l)
            X=x.reshape(2,128,18)
            swap=order[b-1,j].astype(bool)
            X[:,swap,16],X[:,swap,17]=X[:,swap,17].copy(),X[:,swap,16].copy()
            vals=[gate(t[k],X[k]) for k in range(2)]
            prob=np.stack([pair[0] for pair in vals])
            sel=(log//4%2).reshape(2,128)^swap
            np.testing.assert_array_equal(sel,prob>draws[j])
            act=np.where((sel^swap).ravel(),l,o)
            r=2*(log//8)-1
            np.testing.assert_array_equal(r>0,(act==(z>>1&1))|(z>>2&1).astype(bool))
            prev=(z%2,act^(z%2),r)
            returns=np.stack([r[:128],r[128+((np.arange(128)-1)%128)]])
            aa.append((returns-.5)*(l!=o).reshape(2,128))
            xx.append(X);ff.append(np.stack([pair[1] for pair in vals]));pp.append(prob);cc.append(sel)
        grad=[]
        for k in range(2):
            X,F,P,C,A=[np.vstack([v[k] for v in rows]) for rows in (xx,ff,pp,cc,aa)]
            delta=((C-P)*A).ravel()/1536
            dh=delta[:,None]*t[k,304:320]*(1-F*F)
            grad.append(np.concatenate([(X.T@dh).flatten(),dh.sum(axis=0),F.T@delta,[delta.sum()]]))
        grad=np.stack(grad)
        m=.9*m+.1*grad;v=.999*v+.001*grad**2
        t+=.005*(m/(1-.9**b))/(np.sqrt(v/(1-.999**b))+1e-8)
        assert hashlib.sha256(t.tobytes()).digest()==d['digest'][b-1].tobytes(),(a,s,b)
        if b%8==0:np.testing.assert_array_equal(t,d['path'][b//8])
    np.testing.assert_array_equal(m,d['m']);np.testing.assert_array_equal(v,d['v'])
    print(a,s,'all 384 receipts and both choice / payoff histories verified',flush=True)
if __name__=='__main__':
    check()
    env=read('train')['env']
    order=read('order')['bits']
    np.testing.assert_array_equal(order,np.stack([rng(490,b).integers(2,size=(12,128),dtype='i1') for b in TRAIN]))
    for b in TRAIN:
        z=tape(480,b,128)
        er=z['regime']>=.5
        target=z['noise']>=np.where(er,.1,.9)
        np.testing.assert_array_equal(env[b-1],z['p']+2*target+4*z['coin']+8*er)
    for a,s in itertools.product(ARMS,SEEDS):verify(a,s,env)
