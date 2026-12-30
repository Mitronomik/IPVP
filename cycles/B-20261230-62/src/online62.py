"""Operational replay with known horizon. Build counts while logging, then read once."""
from train62 import RUNS,STORE,HOLD,load,load_models,net,np,read,sel
from decide62 import GROUPS,unpack


def record(s,c):
    n,t = s.shape
    counts = np.zeros((n,3),dtype=int)
    log = np.empty((n,t,2),dtype='i1')
    for j,(addr,cmd) in enumerate(zip(s.T,c.T)):
        log[:,j,0],log[:,j,1] = addr,cmd
        if j>=t-t//4:
            counts[np.arange(n),addr] += 1
    return log,counts


def once(log,counts,q,m,reader,w,route):
    n,t,_ = log.shape
    addr = np.eye(3)[q]
    freq = counts/(t//4)
    x = np.column_stack((np.full(n,t/64),m,addr,(addr[:,:,None]*freq[:,None]).reshape(n,9)))
    p = net.value(x,2,route)
    use = p[:,1]-p[:,0]>.02
    out = np.empty(n,dtype='i1')
    visits = np.zeros(n,int)
    for skip in (False,True):
        idx = np.flatnonzero(use==skip)
        if not len(idx):
            continue
        block = log[idx]
        visits[idx] += 1
        s,c = block[:,:,0],block[:,:,1]
        if skip:
            out[idx] = sel.act(w,c,sel.mask(w,s,c,q[idx],m[idx]))
        else:
            out[idx] = net.remember(s,c,q[idx],reader).argmax(1)
    assert (visits==1).all()
    return out,use,p


if __name__=='__main__':
    reader = load_models()['reader']
    models = [load(k) for k in RUNS]
    decisions = 0
    for line in HOLD:
        _,data = read(STORE/f'choices_{line}.zip')
        for tag in GROUPS:
            d = unpack(data,tag)
            log,counts = record(d['s'],d['c'])
            for i,(w,route,_) in enumerate(models):
                out,use,p = once(log,counts,d['q'],d['m'],reader,w,route)
                for k,v in [('policy',out),('use',use),('value',p)]:
                    np.testing.assert_array_equal(v,d[k][i])
                decisions += len(out)
    print('Known horizon, 3 address counters during recording, one reader per decision')
    print('Exact matches for predicted value, routing and actions:',decisions)
