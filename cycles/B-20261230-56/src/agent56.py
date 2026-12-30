"""A student sees only the 72 old positions and continuous teacher outputs."""
import numpy as np

OLD = (16,24,32)
LEGACY = (12,20,28,40,64)
OPEN = tuple(m for m in range(8,65,2) if m not in OLD+LEGACY)
ARMS = ('self','linear','foreign','random')
LIMIT = 4
RIDGE = 1.e-9


def grid(m):
    return (np.arange(m)+.5)/m


X = np.concatenate([grid(m) for m in OLD])


def basis(x,h):
    return np.column_stack((np.ones(len(x)),np.tanh((2*x[:,None]-1)*h[0]+h[1])))


def student(profile,h):
    scale = np.maximum(1.e-12,np.sqrt((profile**2).mean(0)))
    z = basis(X,h)
    y = profile/scale
    beta = np.linalg.solve(z.T @ z + RIDGE*len(X)*np.eye(z.shape[1]),z.T @ y)
    return beta,scale


def interpolate(profile,x):
    order = np.argsort(X)
    u = X[order]
    v = profile[order]/np.maximum(1.e-12,np.sqrt((profile**2).mean(0)))
    lo = np.clip(np.searchsorted(u,x)-1,0,len(u)-2)
    t = ((x-u[lo])/(u[lo+1]-u[lo]))[:,None]
    return v[lo]*(1-t)+v[lo+1]*t


def propose(profile,h,linear=False):
    beta,scale = student(profile,h) if not linear else (None,None)
    forecasts = []
    for m in OPEN:
        y = interpolate(profile,grid(m)) if linear else basis(grid(m),h) @ beta
        weak = y.max(0).argmin()
        missing = -y[:,weak].max()
        overlap = y.min(1)
        if missing>=overlap.max():
            j = y[:,weak].argmax()
            risk,kind = missing,1
        else:
            j = overlap.argmax()
            risk,kind = overlap[j],2
        forecasts.append([m,j,kind,risk])
    return np.array(forecasts),beta,scale


def choose(forecasts,used):
    valid = [r for r in forecasts if int(r[0]) not in used and r[3]>0]
    if not valid:
        return None
    return tuple(map(int,max(valid,key=lambda r:r[3])[:2]))


def draw(seed):
    rng = np.random.default_rng([seed,561])
    return [(int(m),int(rng.integers(m))) for m in rng.permutation(OPEN)[:LIMIT]]


def trials(seed,start):
    rng = np.random.default_rng([seed,562])
    size = 10**rng.uniform(-4,-.5,(4096,1))
    return start+size*rng.normal(size=(4096,len(start)))


def logits(batch,m):
    x = grid(m)
    y = np.tanh(batch[:,None,:8]*x[None,:,None]+batch[:,None,8:16])
    return y @ batch[:,16:32].reshape(-1,8,2)+batch[:,None,32:]


def margin(y,j,scale):
    z = y/scale[:,None,:]
    both_live = z.max(1).min(1)
    exclusivity = -z.min(2)
    return np.minimum(both_live,exclusivity.min(1) if j is None else exclusivity[:,j])


class Repair:
    def __init__(self,pool,target):
        self.pool = pool
        base = np.concatenate([logits(pool,m) for m in OLD],axis=1)
        self.scale = np.maximum(1.e-12,np.sqrt((base**2).mean(1)))
        self.initial = np.full(len(pool),np.inf)
        for m in OLD:
            y = logits(pool,m)
            self.initial = np.minimum(self.initial,margin(y,None,self.scale))
        self.distance = np.abs((y[:,:,0]>0).sum(1)-target)

    def select(self,known):
        safe = self.initial.copy()
        for m,j in known:
            safe = np.minimum(safe,margin(logits(self.pool,m),j,self.scale))
        # Strictly positive margins avoid relying on zero-valued ties.
        valid = np.flatnonzero(safe>0)
        if not len(valid):
            return -1,0,0.
        best = valid[np.lexsort((-safe[valid],self.distance[valid]))[0]]
        return int(best),len(valid),float(safe[best])
