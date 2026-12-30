"""Reconstruct calibration, graph, predictions, actions and physical transitions."""
from pathlib import Path
import hashlib
import sys
import numpy as np


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=3e-12,atol=3e-12,equal_nan=False)


def rotate(x,k):
    a,b = x[...,0],x[...,1]
    return np.stack([(a,b),(-b,a),(-a,-b),(b,-a)][k%4],axis=-1)


def advance(p,v,a,law):
    if law==0:
        speed = .58*v+.55*a
        return np.tanh(.55*p+.71*speed),speed
    other = np.flip(p,axis=-1)
    speed = .45*v+.75*a+.24*other
    return np.tanh(1.05*p+.60*speed+1.1*(other*a)+.35*np.sin(4*other+2*a)),speed


def unpack(row,n):
    parameters = []
    pos = 0
    for shape in ((n,4),(n,n),(2,n),(n,),(2,)):
        size = int(np.prod(shape))
        parameters.append(row[pos:pos+size].reshape(shape))
        pos += size
    assert not row[pos:].any()
    return parameters


def graph(net,rng,law,angle,w):
    # Recreate the 24 diagnostic sequences. D0 receives inverse-rotated commands.
    A,B,C,b,c = net
    p,v = rng.uniform(-.85,.85,(24,2)),rng.uniform(-.6,.6,(24,2))
    h = np.zeros((24,len(b)))
    states,signals = [],[]
    for u in rng.uniform(-1,1,(24,10,2)).swapaxes(0,1):
        inputs = np.concatenate((p,rotate(u,-angle)),axis=1)
        h = np.tanh(inputs@A.T+h@B.T+b)
        p,v = advance(p,v,u,law)
        states.append(h)
        signals.append((h@C.T+c-p)@C)
    states,signals = (np.vstack(z) for z in (states,signals))
    node = np.column_stack((A,C.T,b,states.mean(0),states.std(0),
                            (np.abs(states)>.8).mean(0),np.abs(signals).mean(0),
                            (states*signals).mean(0)))
    z = np.tanh(node@w['a']+w['b'])
    z = z@w['self']+(B@z)@w['into']+(B.T@z)@w['out']+w['bias']
    return np.tanh(z).mean(0)


def code(bank,shuffle=False):
    p,u,y = np.split(bank,3,axis=-1)
    if shuffle:
        u = u[np.arange(len(bank))-1]
    d = y-p
    return np.r_[(u.T@d).flatten()*.25,(p.T@d).flatten()*.25,
                 np.square(d).mean(0),d.mean(0)]


def forward(net,obs,emb,w,mode,start,velocity,goal,law,angle):
    A,B,C,b,c = net
    bank = code(obs,mode=='shuffled')
    if mode=='blank':
        bank[:] = 0
    graph_value = emb if mode not in ('nograph','nod0') else np.zeros_like(emb)
    p,v = start,velocity
    h = np.zeros((len(p),len(b)))
    prior = p
    commands = np.array([[0.,0.],[1,0],[-1,0],[0,1],[0,-1]])
    effects = commands@bank[:4].reshape(2,2)
    physical = rotate(commands,angle)
    slots = np.arange(len(p))
    forecasts,actual,picks = [],[],[]
    for _ in range(4):
        # Construct candidate inputs from public observations, before consulting the goal.
        base = np.broadcast_to(p[:,None],(len(p),5,2))
        u = np.broadcast_to(commands,base.shape)
        hidden = np.tanh(np.concatenate((base,u),axis=2)@A.T+(h@B.T)[:,None]+b)
        d0 = hidden@C.T+c
        if mode=='nod0':
            d0[:] = 0
        lens = np.broadcast_to(np.r_[bank,graph_value],(len(p),5,len(bank)+len(graph_value)))
        x = np.concatenate((base,base-prior[:,None],u,d0,lens,
                            np.broadcast_to(effects,base.shape),base[...,::-1]*effects),axis=-1)
        pred = base+np.tanh(x@w['a']+w['b'])@w['c']+w['d']
        choice = np.argmin(((pred-goal[:,None])**2).sum(-1),axis=1)
        y,u_next = advance(base,v[:,None],physical,law)
        forecasts.append(pred)
        actual.append(y)
        picks.append(choice)
        prior,p = p,y[slots,choice]
        v,h = u_next[slots,choice],hidden[slots,choice]
    return [np.stack(q,axis=1) for q in (forecasts,actual,picks)]


def inspect(root,name,model):
    def read(suffix,keys):
        with np.load(root/(name+suffix+'.npz'),allow_pickle=False) as raw:
            return {k:raw[k] for k in keys}
    z = read('',('log','modes','seeds','law','motor'))
    net_rows = read('-weights',('full',))['full']
    sensors = read('-graph',('calibration','world'))
    moves = read('-moves',('names','goal','velocity','start','forecast','truth','action'))
    def params(prefix):
        return {k[len(prefix):]:v for k,v in model.items() if k.startswith(prefix)}
    encoder = params('full_0_')
    policies = [params('motion_'+(key if key not in ('shuffled','stale') else 'full')+'_')
                for key in moves['names']]
    j = list(z['modes']).index('full')
    largest = 0.
    for i,ids in enumerate(z['seeds']):
        def stream(t,key):
            return np.random.default_rng([*ids,t,key])
        rg = stream(0,601)
        a = int(rg.integers(4))
        b = (a+int(rg.integers(1,4)))%4
        angles = [a,a,b,b] if rg.integers(2) else [a,b,b,a]
        laws = np.array([[0,0,1,1],[0,1,1,0]])[stream(0,1).integers(2)]^int(stream(0,2).integers(2))
        np.testing.assert_array_equal(angles,z['motor'][i])
        np.testing.assert_array_equal(laws,z['law'][i])
        for t,(law,angle) in enumerate(zip(laws,angles,strict=True)):
            rng = stream(t,610)
            p,v = rng.uniform(-.85,.85,(12,2)),rng.uniform(-.6,.6,(12,2))
            u = rng.uniform(-1,1,(12,2))
            observations = np.column_stack((p,u,advance(p,v,rotate(u,angle),law)[0]))
            close(observations,sensors['calibration'][i,t])
            close(code(observations),sensors['world'][i,t])
            rng = stream(t,711)
            init = [rng.uniform(-r,r,(4,2)) for r in (.85,.6,.8)]
            for k,val in zip(('start','velocity','goal'),init,strict=True):
                np.testing.assert_array_equal(moves[k][i,t],val)
            n = int(z['log'][i,j,t,3])
            net = unpack(net_rows[i,t],n)
            emb = graph(net,stream(t,11),law,angle,encoder)
            for k,key in enumerate(moves['names']):
                source = t-1 if key=='stale' and t else t
                pred,y,pick = forward(net,sensors['calibration'][i,source],emb,
                                      policies[k],key,*init,law,angle)
                expected = moves['forecast'][i,t,k]
                largest = max(largest,float(abs(pred-expected).max()))
                close(pred,expected)
                close(y,moves['truth'][i,t,k])
                np.testing.assert_array_equal(pick,moves['action'][i,t,k])
    print(name,len(z['seeds'])*4*12,'calibration moves,',moves['action'].size,'choices,',
          moves['forecast'].size//2,'candidate outcomes, max forecast discrepancy',largest)


def verify(root):
    with np.load(root/'models.npz',allow_pickle=False) as w:
        model = {k:w[k] for k in w.files}
    for path in [root/'models.npz']+[root/(name+s+'.npz') for name in ('test','confirm')
                                     for s in ('-weights','-graph')]:
        print(hashlib.sha256(path.read_bytes()).hexdigest(),path.name)
    for name in ('test','confirm'):
        inspect(root,name,model)


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B replay_moves19.py LIFE_RESULTS')
    verify(Path(sys.argv[1]))
