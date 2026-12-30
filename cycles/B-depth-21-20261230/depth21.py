"""B-depth-21. Predict paired growth effects, then propagate only the chosen D0."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

ACTIONS = ('K','R','N','GR','GN')
MODES = ('full','nograph','nogrow','N','R','K')
PRICE = np.array([0.,0.,.01,0.,.01])
SPLITS = {'test':213101,'confirm':213201}
CHOICE = '057ba537996403df388aae0e173026518d95babb'
SRC = {'SHA256SUMS':'c2a4bd33b814712dc8f9174f0ab31cfcbde777d9ed02432586f5fa9a576b0b14',
       '../../imports/life-h19/20261230/results/prior-graph.npz':'f313d8db95a75c5a1abfccdb19cb481b5d3121b990d4e040b230f007abf5f73c',
       '../../imports/life-h19/20261230/results/terminal-graph.npz':'752c02c5ae8e9b8964084a2f9ee7b314124de99bb7091ae8a7e51bb65b8be877',
       '../../imports/life-h19/20261230/results/models.npz':'3b3eabcc9d0ae1b2747d3315f5e1a2b795fe8ffac5167198d2a3b85c87e7223e',
       '../../imports/life-h19/20261230/life19.py':'005ad278f9249aab2edc192c9a027907bd9ada8bfb16bd458802c771d34fbca5'}


def source(path):
    files = SRC.copy()
    for digest,filename in (line.split('  ') for line in (path/'SHA256SUMS').read_text().splitlines()):
        if filename.startswith('raw/outcomes-'):
            files[filename] = digest
    for filename,digest in files.items():
        if sha256((path/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError(filename)
    base = path.parents[1]/'imports/life-h19/20261230'
    sys.path.insert(0,str(base))
    import life19 as env
    with np.load(base/'results/models.npz',allow_pickle=False) as raw:
        encoder = {k[7:]:raw[k] for k in raw.files if k.startswith('full_0_')}
    return env,encoder,files


def feature(x,world,archive,known,embedding):
    return np.concatenate([x[...,:5],world,archive,known,embedding],axis=-1)


def cost0(book):
    return (.8*book[...,0]+.2*book[...,1]+5.e-10*book[...,2]).mean(-1)


def margins(j):
    return j[...,[0,0,1,2]]-j[...,[1,2,3,4]]


def training(path,env,encoder):
    parts = []
    for name,start,n in [('prior',191001,160),('terminal',190901,48)]:
        records = []
        for s in range(start,start+4):
            with np.load(path/f'raw/outcomes-{s}.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['seeds'],[(s,i) for i in range(n)])
                np.testing.assert_array_equal(z['actions'],ACTIONS)
                records.append(margins(cost0(z['ledger'])))
        with np.load(path/f'../../imports/life-h19/20261230/results/{name}-graph.npz',
                     allow_pickle=False) as z:
            code = env.encode(z['node'],z['edge'],encoder,'full')
            world,x = z['world'],z['x']
        # Every archived H19 continuation (including a paid trial) obtained fresh blocks.
        archive = np.zeros_like(world)
        archive[:,1:] = world[:,:-1]
        known = np.ones_like(world[...,:1])
        known[:,0] = 0
        parts.append((feature(x,world,archive,known,code),np.concatenate(records)))
    x,y = (np.concatenate(a).reshape(3328,-1) for a in zip(*parts))
    assert x.shape==(3328,38) and np.isfinite(y[:,2]).sum()==2390
    np.testing.assert_array_equal(np.isfinite(y[:,2:]),np.repeat(x[:,:1]<.75,2,axis=1))
    return x,y


def fit(x,y,graph):
    valid = np.isfinite(y)
    out = dict(center=x.mean(0),scale=np.maximum(x.std(0),1e-8),mu=np.nanmean(y,0),sd=np.nanstd(y,0))
    x = (x-out['center'])/out['scale']
    if not graph:
        x[:,-8:] = 0
    labels = np.where(valid,(y-out['mu'])/out['sd'],0.)
    r = np.random.default_rng(213001)
    params = [r.normal(size=(38,32))/np.sqrt(38),np.zeros(32),
              r.normal(size=(32,4))/np.sqrt(32),np.zeros(4)]
    moment,second = [[np.zeros_like(p) for p in params] for _ in range(2)]
    trace = []
    for step in range(1,151):
        a,b,c,d = params
        z = np.tanh(x@a+b)
        err = ((z@c+d)-labels)*valid
        trace.append((err**2).sum(0)/valid.sum(0))
        grad = .5*err/valid.sum(0)
        hidden = (grad@c.T)*(1-z*z)
        for p,m,v,g in zip(params,moment,second,(x.T@hidden,hidden.sum(0),z.T@grad,grad.sum(0))):
            m[:] = .9*m+.1*g
            v[:] = .999*v+.001*g*g
            p -= .01*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1.e-8)
    return dict(out,trace=np.stack(trace),**dict(zip('abcd',params)))


def predict(x,w,graph):
    z = (x-w['center'])/w['scale']
    if not graph:
        z[...,-8:] = 0
    return (np.tanh(z@w['a']+w['b'])@w['c']+w['d'])*w['sd']+w['mu']


def decide(pred,width,grow=True):
    r,n,g,h = pred
    scores = np.array([0.,r,n,r+g,n+h])-PRICE
    return int(np.argmax(scores[:5 if grow and width<9 else 3]))


def alternative(e,t,net,action,archive):
    env = ENV
    assert 0<=action<5 and (action<3 or net.n<9)
    child = net.grow(3,e.rng(t,30),cap=9) if action>=3 else deepcopy(net)
    if action>=3:
        check = e.sample(t,11,24)[0]
        np.testing.assert_allclose(net.forward(check)[0],child.forward(check)[0],atol=1.e-12,rtol=0.)
    ledger = []
    for j in range(4):
        fee = 12000 if j==0 else 0
        mac,steps = 0,0
        if action:
            if action in (2,4):
                data = e.sample(t,300+j,40)
            elif archive<0:
                data = e.sample(0,100+e.warm-4+j,40,True)
            else:
                data = e.sample(archive,300+j,40)
            mac,steps = env.h.work(child,data,fee,0)
        ledger.append([child.loss(e.sample(t,400+j,96)),child.loss(e.sample(t,500+j,96,True)),fee+mac,steps])
    return child,np.array(ledger)


def setup(path,models):
    global ENV,ENCODER,MODELS
    ENV,ENCODER,_ = source(path)
    MODELS = models


def line(ids):
    env = ENV
    e = env.Env(ids)
    full,blank = MODELS
    nets = [e.start]*len(MODES)
    archives = [-1]*len(MODES)
    steps = []
    for t in range(4):
        world = env.world_code(e.cal[t])
        # These choices are all frozen before the first live or shadow continuation at t.
        rows = []
        for p,(net,last) in enumerate(zip(nets,archives)):
            node,edge = env.graph(net,e.sample(t,11,24))
            code = env.encode(node,edge,ENCODER,'full')
            old = env.world_code(e.cal[last]) if last>=0 else np.zeros(12)
            x = feature(e.observe(net,t,0.),world,old,np.array([float(last>=0)]),code)
            forecast = np.stack((predict(x,full,True),predict(x,blank,False)))
            if p<3:
                action = decide(forecast[int(p==1)],net.n,p!=2)
            else:
                action = (2,1,0)[p-3]
            rows.append(dict(width=net.n,archive=last,x=x,forecast=forecast,action=action))
        parent = env.h.pack(nets[0])
        book = np.full((5,4,4),np.nan)
        ends = np.full((5,230),np.nan)
        cache = {}
        for p,row in enumerate(rows):
            net = nets[p]
            keys = range(5 if net.n<9 else 3) if p==0 else [row['action']]
            for action in keys:
                key = (net.n,env.h.pack(net).tobytes(),action,archives[p] if action in (1,3) else -1)
                if key not in cache:
                    cache[key] = alternative(e,t,net,action,archives[p])
                model,record = cache[key]
                if p==0:
                    book[action] = record
                    ends[action] = env.h.pack(model)
                if action==row['action']:
                    row['ledger'] = record
                    row['after'] = env.h.pack(model)
                    nets[p] = model
            if row['action'] in (2,4):
                archives[p] = t
            if p==0:
                np.testing.assert_array_equal(env.h.pack(net),parent)
        steps.append(dict(**env.stack(rows),book=book,ends=ends))
    return dict(seeds=ids,warm=e.warm,law=e.law,motor=e.motor,start=env.h.pack(e.start),**env.stack(steps))


def analyze(data,baseline,env):
    width = data['width'][:,:,0]
    eligible = width<9
    action = data['action']
    path = cost0(data['ledger'])+PRICE[action]
    book = cost0(data['book'])+PRICE
    full = path[:,:,0]
    selected = action[:,:,0]
    actual = margins(book)[...,2:]
    forecasts = data['forecast'][:,:,0]
    guess = forecasts[...,0,2:]
    no_graph = forecasts[...,1,2:]
    local = forecasts[...,0,:2]-PRICE[1:3]
    no_growth = np.concatenate([np.zeros_like(local[...,:1]),local],axis=-1).argmax(-1)
    fixed = np.take_along_axis(book,no_growth[...,None],axis=-1)[...,0]
    reference = baseline[(width//3-1).clip(0,1)]
    def error(pred):
        return np.nanmean((pred-actual)**2,axis=1)
    base,net,blank = map(error,[reference,guess,no_graph])
    diff = dict(archive=base[:,0]-net[:,0],new=base[:,1]-net[:,1],
                graph_forecast=(blank-net).mean(1),local=(fixed-full).mean(1),
                no_growth=(path[:,:,2]-full).mean(1),no_graph=(path[:,:,1]-full).mean(1),
                always_N=(path[:,:,3]-full).mean(1))
    tests = env.h.family(diff)
    primary = all(tests[k]['passed'] for k in ('archive','new'))
    growth = selected>=3
    lines = int(growth.any(1).sum())
    old = data['ledger'][...,1].mean((0,1,3))
    safe = bool(old[0]-old[2]<=.002)
    practical = lines>=12 and safe and all(v['passed'] for v in tests.values())
    opt = np.nanargmin(book,axis=-1)
    same = np.take_along_axis(book,np.maximum(selected-2,0)[...,None],axis=-1)[...,0]
    mode = np.stack([data['law'],data['motor']],axis=-1)
    prev = np.roll(mode,1,axis=1)
    repeat = (mode==prev).all(-1)
    repeat[:,0] = False
    first = np.arange(4)[None,:]==0
    ret = (mode==mode[:,:1]).all(-1)&~(repeat|first)
    changed = ~(first|repeat|ret)
    def group(mask):
        mask = np.broadcast_to(mask,growth.shape)
        picked = mask&growth
        return dict(n=int(mask.sum()),eligible=int((mask&eligible).sum()),
                    choose=int(picked.sum()),helped=int((picked&(same>full)).sum()),
                    hurt=int((picked&(same<full)).sum()),oracle=int(((opt>=3)&mask).sum()),
                    missed=int(((opt>=3)&~growth&mask).sum()),right=int(((opt==selected)&picked).sum()),
                    mean_regret=float((full-np.nanmin(book,axis=-1))[mask].mean()) if mask.any() else None)
    return dict(primary=primary,practical=bool(practical),safe=safe,growth_lines=lines,
                tests=tests,rmse={k:np.sqrt(v.mean(0)).tolist() for k,v in zip(('width','full','nograph'),(base,net,blank))},
                J=dict(zip(MODES,path.mean((0,1)).tolist())),old=dict(zip(MODES,old.tolist())),
                counts={m:np.bincount(action[...,i].ravel(),minlength=5).tolist() for i,m in enumerate(MODES)},
                groups={k:group(v) for k,v in dict(all=True,first=first,repeat=repeat,changed=changed,returning=ret).items()})


def main(path,out):
    env,encoder,files = source(path)
    out.mkdir(exist_ok=False)
    x,y = training(path,env,encoder)
    baseline = np.stack([y[x[:,0]==n/12,2:].mean(0) for n in (3,6)])
    models = [fit(x,y,b) for b in (True,False)]
    np.savez_compressed(out/'training.npz',x=x,y=y,baseline=baseline,
                        **{mode+'_'+k:v for mode,w in zip(MODES,models) for k,v in w.items()})
    print('H19 encoder fixed. D-choice controllers frozen after 3328 records.',flush=True)
    result = dict(source=CHOICE,sha256=files,actions=ACTIONS,modes=MODES)
    with ProcessPoolExecutor(max_workers=3,initializer=setup,initargs=(path,models)) as pool:
        for name,base in SPLITS.items():
            blocks = []
            for s in range(base,base+4):
                values = env.stack(list(pool.map(line,[(s,i) for i in range(32)])))
                np.savez_compressed(out/f'{s}.npz',**values)
                blocks.append(values)
                print(name,s,'32 lines',flush=True)
            data = {k:np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
            result[name] = analyze(data,baseline,env)
    result['passed'] = all(result[name]['practical'] for name in SPLITS)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B depth21.py CHOICE_DIR OUT')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
