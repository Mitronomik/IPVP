"""Exact controls and training checks with non-study seeds only."""
import numpy as np
from itertools import product
from fractions import Fraction as F
import time
from experiment import Agent,episode,batch,pack,unpack,passes
def oracle():
    for length in (2,4,6):
        purchased=[]
        total=F()
        for row in product((0,1),repeat=length):
            pos=sum(row)
            active=F(4**pos,2*5**length)
            auto=F(4**(length-pos),2*5**length)
            mass=active+auto
            hit=lambda a,b:max((4*a+b)/5,(a+b)/2)
            stop=hit(active,auto)
            check=hit(9*active/10,auto/10)+hit(active/10,9*auto/10)-mass/25
            assert (check>stop)==(pos==length//2)
            if check>stop:purchased.append(''.join(map(str,row)))
            total+=max(stop,check)
        print(length,'buy histories',purchased,'ideal utility',float(total))
    assert abs(float((4*F(16,17)+F(1,17))/5)-.7647058823529411)<1e-10
    for length in (1,2,3,4,5,6):
        sequences=np.array(list(product([0,1],repeat=length))).T
        group=[]
        for c in sequences.T:
            correct=[]
            for delay in (1,2):
                mask=passes(sequences,c[:,None],delay)
                assert mask.sum()==1
                ans=sequences[:,mask][:,0]
                slow=[0]*delay
                for bit in c:slow.append(int(bit)^slow[-delay])
                assert slow[delay:]==list(ans)
                correct.append(ans)
            if not np.array_equal(*correct) and all(np.any(correct[1][k:]!=correct[1][:-k]) for k in (1,2,3)):group.append(c)
        print(length,'contexts',2**length,'strict',len(group))
def check():
    rng=np.random.default_rng(591)
    errors=[]
    for j in (0,1,3,5):
        net=Agent(473,'float64')
        x,c,r,d=episode(rng,j,96)
        obs,value=batch(net,x,c,simulation=(2,r,d))
        assert set(obs[0])=={0,1,2}
        grads=[{k:v.copy() for k,v in sub.g.items()} for sub in [net.g,net.p]]
        xx,cc,oo=unpack(pack(x,c,obs),len(x),len(c))
        assert np.array_equal(xx,x) and np.array_equal(c[:,obs[0]==2],cc[:,obs[0]==2])
        assert all(np.array_equal(a,b) for a,b in zip(obs,oo))
        assert value==batch(net,xx,cc,observed=oo)[1]
        for sub,grad in zip([net.g,net.p],grads):
            for k,v in sub.p.items():
                dr=rng.normal(size=v.shape);dr/=np.linalg.norm(dr)
                initial=v.copy();eps=1e-5
                v[:]=initial+eps*dr
                plus=batch(net,xx,cc,observed=oo)[1]
                v[:]=initial-eps*dr
                minus=batch(net,xx,cc,observed=oo)[1]
                v[:]=initial
                errors.append(abs((plus-minus)/(2*eps)-(dr*grad[k]).sum()))
        alt,_=batch(net,x,c,simulation=(1,r^1,d))
        assert np.array_equal(alt[0],obs[0]) and np.array_equal(alt[1],obs[1])
    print('hidden inputs, replay and gradients OK, maximum error',max(errors))
    assert max(errors)<1e-7
    a=Agent(154);b=Agent(154);start=time.monotonic()
    for j in range(60):
        x,c,r,draws=episode(rng,j)
        o,_=batch(a,x,c,simulation=(1,r,draws))
        xx,cc,oo=unpack(pack(x,c,o),len(x),len(c))
        batch(b,xx,cc,observed=oo)
        a.step();b.step()
    for X,Y in [(a.g,b.g),(a.p,b.p)]:
        for k,v in X.p.items():assert v.tobytes()==Y.p[k].tobytes()
    print('bitwise replay OK, seconds per paired batch',(time.monotonic()-start)/60)
if __name__=='__main__':oracle();check()
