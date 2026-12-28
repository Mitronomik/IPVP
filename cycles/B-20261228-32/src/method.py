"""Model of sensory consequences, probe synthesis and response calibration. No environment parameters."""
import numpy as np
from scipy.special import expit
from family import Adam,fit,assign,evaluate_groups,gates

HABIT=np.eye(7)[0]
COST=.04


def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.broadcast_to(HABIT,x.shape).copy(),where=norm>1.e-14)


def response(m,x):
    return (x@m['W']+m['b'])**2@m['V']+m['c']


def learn(seed,x,actions,bit):
    """Fit nonlinear conditional log odds using only the actual action on each scene."""
    rng=np.random.default_rng(seed)
    m=dict(W=rng.normal(0,.12,(x.shape[1],16)),b=rng.normal(0,.35,16),
           V=rng.normal(0,.15,(16,7)),c=np.zeros(7))
    opt=Adam()
    history=[]
    for step in range(160):
        i=rng.integers(len(x),size=192)
        t,u=x[i],actions[i]
        h=t@m['W']+m['b']
        scores=(h*h)@m['V']+m['c']
        p=expit(np.sum(u*scores,axis=1))
        d=(p-bit[i])[:,None]*u/len(i)
        dh=2*h*(d@m['V'].T)
        grad=dict(W=t.T@dh+.006*m['W'],b=dh.sum(0),V=(h*h).T@d+.006*m['V'],c=d.sum(0))
        opt.step(m,grad,.018)
        if step%16==15: history.append(np.mean((p-bit[i])**2))
    return dict(**m,history=np.array(history))


def synthesize(model,x,start):
    """Ascent on the variance of predicted log odds, constrained to unit energy."""
    z=response(model,x)
    z-=z.mean(axis=0)
    trajectory=[start]
    for _ in range(24):
        grad=z.T@(z@trajectory[-1])*(2/len(x))
        trajectory.append(unit(trajectory[-1]+unit(grad)))
    return np.stack(trajectory)


def classify(seed,x,old,bit,x_future):
    m,curve=fit(np.random.default_rng(seed),x[:1024],bit[:1024])
    g=assign(m,x)
    _,_,loss=evaluate_groups(old,g,bit,1024)
    return dict(**m,curve=curve,loss=loss),assign(m,x_future)


def calibrate(groups,actions,bits):
    """Ridge response surface per class. No true direction, polarity or intercept supplied."""
    table=[]
    for k in range(4):
        select=groups==k
        x=np.column_stack([np.ones(select.sum()),actions[select]])
        table.append(np.linalg.solve(x.T@x+np.diag([.01]+[3.]*7),x.T@bits[select]))
    return np.stack(table)


def compare(table,g,side,observe,judge):
    options=unit(table[:,1:])
    trial=np.where(side[:,None],options[g],HABIT)
    feedback=observe(trial)
    scores=np.array([feedback[side==j].mean() for j in (0,1)])
    return dict(trial=feedback,compare=scores,accept=np.array(gates(judge,scores)))


def predict(table,groups,actions):
    rows=table[groups]
    return np.clip(rows[:,0]+np.sum(rows[:,1:]*actions,axis=1),0.,1.)
