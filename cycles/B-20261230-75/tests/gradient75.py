"""Check the exact objective and derivatives against direct recurrence and differences."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train75 import np,softmax,J,R,initial,inputs,objective,environment,CURRICULA


def test():
    rng = np.random.default_rng(42)
    x = inputs(rng.normal(size=(8,4)))
    g,event = environment(rng.normal(size=(8,2,2,2)))
    w = initial(88)
    worst = 0.
    for schedule in CURRICULA.values():
        score,grads = objective(w,x,g,event,schedule)
        p = softmax(np.tanh(x@w['a']+w['b'])@w['c']+w['d'],axis=-1).reshape(R,8,J,2,4)
        trans = softmax(w['transition'],axis=-1)
        direct = np.zeros(R)
        for h,weight in schedule:
            q = np.zeros((R,8,J))
            q[:,:,0] = 1.
            for t in range(64):
                i = int(t>=h*16)
                action = q[:,:,:,None,None]*p
                direct += weight*(action*g[None,:,i,None]).sum((1,2,3,4))/(8*64)
                e = np.einsum('rbjsa,sae->rbje',action,event[i])
                q = np.einsum('rbje,rjek->rbk',e,trans)
        np.testing.assert_allclose(score,direct,atol=1.e-12)
        for key,value in w.items():
            for _ in range(6):
                d = rng.normal(size=value.shape)
                def trial(sign):
                    return objective(dict(w,**{key:value+sign*1.e-5*d}),x,g,event,schedule)[0]
                numerical = (trial(1)-trial(-1))/2.e-5
                analytic = (grads[key]*d).reshape(R,-1).sum(1)
                worst = max(worst,np.max(abs(numerical-analytic)))
        assert worst<1.e-7
    print('Direct 64-step recurrence OK. Maximum directional derivative error',worst)


if __name__=='__main__':
    test()
