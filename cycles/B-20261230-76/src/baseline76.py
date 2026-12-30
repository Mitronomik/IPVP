"""Fit decay factors using only independent, single-shift simulations."""
from train76 import np,sys,T,I,SIGN,sample,rates,potential,observe,seal,SENSOR


def benefit(p,c):
    return p*c-SENSOR*(p*c+(1-p)*c[...,I^1])


def rule(env,alpha,beta):
    # Source error from observed loss plus disagreement. Cost from executed errors.
    n = env[0].shape[1]
    p = np.full((n,2),.25)
    c = np.full((n,2),2.1)
    choices = []
    for t in range(T):
        a = benefit(p[:,I//2],c[:,SIGN]).argmax(1)
        choices.append(a)
        _,loss,d = observe(*(v[t] for v in env),a)
        wrong = (loss!=0)^((a[:,None]==I)&d[:,None])
        p += alpha*(wrong.reshape(n,2,2).mean(2)-p)
        executed = SIGN^((a[:,None]==I)&d[:,None])
        for j in range(2):
            mask = (loss>0)&(executed==j)
            nwrong = mask.sum(1)
            mean = (mask*loss).sum(1)/np.maximum(nwrong,1)
            c[:,j] += (1-(1-beta)**nwrong)*(mean-c[:,j])
    return np.array(choices)


def tune(mode):
    _,_,states,u = sample(np.random.default_rng(7602),2048)
    p,c = rates(states[:,:,0],states[:,:,1])
    env = potential(p,c,u)
    grid = []
    for a in (.03,.08,.15,.25,.40):
        for b in (.05,.12,.25,.45,.75):
            act = rule(env,a,b)
            loss = observe(*env,act)[1].sum(-1).mean()
            grid.append((a,b,loss))
    z = np.array(grid)
    seal('baseline',dict(scores=z,best=z[z[:,2].argmin(),:2]),dict(seed=7602,n=2048),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    tune(mode)
