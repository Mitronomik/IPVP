"""Life-H14. Independent continuations of the archived Life 0.2 lines."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / 'life-02' / '20261229'
if not OLD.is_dir():
    OLD = HERE.parents[1] / 'Life02'
PIN = '8ebc12d0196c783dfa86caf1194b147782cbd18ea99f33f134b07b2019b1f55e'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

if sha(OLD/'SHA256SUMS')!=PIN:
    raise ValueError('Check Life 0.2 manifest')
KEYS = {p:h for h,p in (s.split('  ',1) for s in (OLD/'SHA256SUMS').read_text().splitlines())}
for name in ['life02.py','Life/life.py','D-open/development/D-20261228-01/d0.py','analyze.py']:
    if sha(OLD/name)!=KEYS[name]:
        raise ValueError(name)
sys.path.insert(0,str(OLD))
import life02 as L
from analyze import unpack

life, d0 = L.life,L.d0
MODES = ('net','hold','open','slow','v02')
COLUMNS = ('n','available','ask','admit','accepted','start','end','mac','extra',
           'pre','post','mse0','mse1','parent_error','trial_error','estimate','lr','op',
           'first','fresh_parent','fresh_child','worst_archive_ratio')
IDX = {n:i for i,n in enumerate(COLUMNS)}
RATE = .0005/1e6
PRIMARY = ('early','resume','later','slow')
ACTIVE = ('hold','open','v02')


def get_start(seed,line):
    name = f'raw/{seed}-{line:02}.npz'
    assert sha(OLD/name)==KEYS[name]
    doc,w,a = L.read(OLD/name)
    assert (doc['seed'],doc['line'])==(seed,line)
    it = unpack(a,w)
    for _ in range(13):
        model = next(it)[list(doc['modes']).index('v02')]
    s = dict(model=model,attempts=[0]*3,wins=[0]*3,slow=[],lr=.06)
    for row in doc['events'][:12]:
        e = row['events']['v02']
        op = life.OPS.index(e['operation'])
        s['attempts'][op] += 1
        s['wins'][op] += int(e['accepted'])
        s['lr'] = e['lr']
        s['last'] = e['first'][0]
        s['slow'] = (s['slow']+[bool(s['last']>.01 and s['last']>.9*e['before'])])[-3:]
    return s


def data(now,records):
    return (d0.concat(d0.split(now,0,24),*(d0.split(x,0,4) for x in records)),
            d0.split(now,24,36),d0.split(now,36),[d0.split(x,36,40) for x in records])


def training_start(seed,line):
    model = d0.RNN.new(3,life.stream(seed,line,0,0))
    s = dict(model=model,attempts=[0]*3,wins=[0]*3,slow=[],lr=.06)
    history = []
    for g in range(1,13):
        obs = life.observed(seed,line,g)
        e = L.update('v02',s,life.stream(seed,line,g,30),g,*data(obs,history))
        s['last'] = e['first'][0]
        history = ([history[0]]+history[-2:]+[obs]) if len(history)==4 else history+[obs]
    return s


def features(n,lr,before,after,last,slow):
    return np.array([n,lr,before,after,before-after,after/(before+1.e-12),
                     last,after-last,np.mean(slow)],dtype=float)


def fit(x,y):
    center = x.mean(axis=0)
    scale = np.maximum(1.e-9,x.std(axis=0))
    hidden = np.random.default_rng(2026123031).normal(0,1/3,(9,16))
    z = np.tanh(((x-center)/scale)@hidden)
    mean = z.mean(0)
    z = z-mean
    coef = np.linalg.solve(z.T@z+10*np.eye(16),z.T@(y-y.mean()))
    return dict(center=center,scale=scale,hidden=hidden,coef=coef,
                intercept=np.asarray(y.mean()-mean@coef))


def predict(net,x):
    return float(np.tanh(((x-net['center'])/net['scale'])@net['hidden'])@net['coef']+net['intercept'])


def decision(mode,available,pred,slow):
    allowed = {'net':pred>0,'hold':False,'open':True,'slow':len(slow)==3 and sum(slow)>=2}
    return bool(available and allowed[mode])


def grow_step(mode,s,batch,val,fresh,old,rng,net):
    # No test panel or law is an argument. Start both branches from the same weights.
    p = s['model']
    available = p.n<12
    saved = copy.deepcopy(p) if available else None
    before = p.loss(val)
    mac = 2*d0.forecast_macs(p,val)
    for _ in range(6):
        mac += p.train(batch,s['lr'])
    after = p.loss(val)
    x = features(p.n,s['lr'],before,after,s['last'],s['slow'])
    pred = predict(net,x) if mode=='net' else 0.
    ask = decision(mode,available,pred,s['slow'])
    # Shadow evaluation below is deliberately after fixing the decision.
    child,extra,admit = p,0,False
    first,second,archive = [after,after],None,[]
    if available:
        child = saved.grow(3,rng,cap=12)
        np.testing.assert_allclose(saved.forward(val[0])[0],child.forward(val[0])[0],atol=1.e-12,rtol=0)
        for _ in range(6):
            extra += child.train(batch,s['lr'])
        extra += d0.forecast_macs(child,val)
        first[1] = child.loss(val)
        if first[1]<after and first[1]<=.95*after:
            for panel in [fresh,*old]:
                extra += sum(d0.forecast_macs(m,panel) for m in (p,child))
            second = [m.loss(fresh) for m in (p,child)]
            archive = [[m.loss(h) for m in (p,child)] for h in old]
        admit = L.accepted(first,second,archive,0,False)
    chosen = child if admit else p
    if ask:
        s['model'] = chosen
    s['slow'] = (s['slow']+[bool(after>.01 and after>.9*before)])[-3:]
    s['last'] = after
    charged = mac+int(ask)*extra+160*int(mode=='net')
    assert charged<=L.CAP and mac+extra+160<=L.CAP
    fields = dict(n=p.n,available=available,ask=ask,admit=admit,accepted=ask and admit,
                  start=mac,end=s['model'].n,mac=charged,extra=extra,pre=before,post=after,
                  estimate=pred,lr=s['lr'],op=0,first=first[1],
                  fresh_parent=second[0] if second else -1.,fresh_child=second[1] if second else -1.,
                  worst_archive_ratio=max([b/a for a,b in archive],default=-1.))
    return fields,x,p,chosen


def context(seed,line,source):
    k = int(life.stream(seed,line,0,60).integers(8,13))
    history = [life.observed(source,line,g) for g in (1,10,11,12)]
    return k,history


def train(smoke):
    rows = []
    for seed in range(2026123011,2026123014):
        for line in range(1 if smoke else 12):
            sn = seed+100 if smoke else seed
            state = training_start(sn,line)
            for changed in range(2):
                k,hist = context(sn,line,sn)
                s = copy.deepcopy(state)
                for t in range(1,21):
                    law = int(changed and t>k)
                    obs = d0.world(life.stream(sn,line,t,10),48,law)
                    args = data(obs,hist)
                    ev,x,parent,chosen = grow_step('open',s,*args,life.stream(sn,line,t,30),None)
                    if ev['available'] and (not changed or t>k):
                        target = d0.world(life.stream(sn,line,t,70),64,law)
                        rows.append([sn,line,changed,t,k,*x,parent.loss(target),chosen.loss(target),ev['extra']])
                    hist = [hist[0],*hist[-2:],obs]
    rows = np.array(rows)
    y = rows[:,-3]-rows[:,-2]-rows[:,-1]*RATE
    return dict(rows=rows,**fit(rows[:,5:-3],y))


def pack(model):
    a = np.concatenate([p.ravel() for p in model.arrays()])
    return np.pad(a,(0,230-len(a)))


def baseline(s,rng,t,args):
    n = s['model'].n
    ev = L.update('v02',s,rng,t+12,*args)
    af = ev['first']
    second = ev['fresh']
    return dict(n=n,available=n<12,ask=ev['operation']=='grow',admit=ev['accepted'],
                accepted=ev['accepted'],start=-1,end=s['model'].n,mac=ev['macs'],extra=0,
                pre=ev['before'],post=af[0],estimate=0.,lr=ev['lr'],op=life.OPS.index(ev['operation']),
                first=af[1],fresh_parent=second[0] if second else -1.,
                fresh_child=second[1] if second else -1.,
                worst_archive_ratio=max([b/a for a,b in ev['archive']],default=-1.))

def simulate(i,line,net,smoke=False):
    source = L.SEEDS[i]
    seed = 2026123021+i+100*int(smoke)
    init = get_start(source,line)
    table = np.zeros((2,5,20,len(COLUMNS)))
    weights = np.zeros((2,5,21,230))
    inputs = np.zeros((2,20,9))
    for changed in range(2):
        k,hist = context(seed,line,source)
        states = [copy.deepcopy(init) for mode in MODES]
        weights[changed,:,0] = pack(init['model'])
        for t in range(1,21):
            law = int(changed and t>k)
            obs = d0.world(life.stream(seed,line,t,10),48,law)
            args = data(obs,hist)
            trials = []
            for j,(mode,s) in enumerate(zip(MODES,states)):
                rng = life.stream(seed,line,t,30)
                if mode=='v02':
                    ev = baseline(s,rng,t,args)
                    parent = chosen = s['model']
                else:
                    ev,x,parent,chosen = grow_step(mode,s,*args,rng,net)
                    if j==0:
                        inputs[changed,t-1] = x
                assert ev['mac']<=L.CAP
                trials.append((ev,parent,chosen))
                weights[changed,j,t] = pack(s['model'])
            exams = [d0.world(life.stream(seed,line,t,20+m),64,m) for m in range(2)]
            for j,(ev,parent,chosen) in enumerate(trials):
                model = states[j]['model']
                ev.update(mse0=model.loss(exams[0]),mse1=model.loss(exams[1]),
                          parent_error=parent.loss(exams[law]),trial_error=chosen.loss(exams[law]))
                table[changed,j,t-1] = [ev[name] for name in COLUMNS]
            hist = [hist[0],*hist[-2:],obs]
    np.testing.assert_array_equal(weights[0,:,:k+1],weights[1,:,:k+1])
    np.testing.assert_array_equal(table[0,:,:k],table[1,:,:k])
    return dict(records=table,weights=weights,inputs=inputs,k=np.array(k),
                ids=np.array([source,seed,line]),initial=np.array([init['lr'],init['last'],*init['slow'],
                    *init['attempts'],*init['wins']]))


def metrics(data):
    tab,k = data['records'],int(data['k'])
    assert np.isfinite(tab).all() and tab.shape==(2,5,20,len(COLUMNS))
    c = {name:tab[...,i] for i,name in enumerate(COLUMNS)}
    changed = (np.arange(20)>=k)[None,None,:]&np.arange(2,dtype=bool)[:,None,None]
    mse = np.where(changed,c['mse1'],c['mse0'])
    loss = mse+c['mac']*RATE
    gain = c['parent_error']-c['trial_error']-c['extra']*RATE
    assert np.all(c['mac']<=L.CAP)
    np.testing.assert_allclose(mse[:,:4],np.where(c['ask'],c['trial_error'],c['parent_error'])[:,:4],
                               atol=1e-14,rtol=0)
    ask = c['ask'][:,0].astype(bool)
    take = c['accepted'][:,0].astype(bool)
    can = c['available'][:,0].astype(bool)
    wait = (~ask&can)[:,k-2:k]
    waited = wait.all(1)
    after = ask[:,k:k+4]
    again = waited & after.any(1)
    profit = gain[:,0]
    prefix = waited & (profit[:,k-2:k]<0).all(1)
    winner = (profit[:,k:k+4]>0)&can[:,k:k+4]
    success = prefix & (after&winner).any(1)
    opportunity = ((profit[:,k-2:k]<0)&can[:,k-2:k]).all(1)&winner.any(1)
    mean = loss.mean((0,2))
    ans = dict(early=(loss[0,2,:k]-loss[0,0,:k]).mean(),resume=int(again[1])-int(again[0]),
               later=(loss[1,1,k:]-loss[1,0,k:]).mean(),slow=mean[3]-mean[0],
               hold=mean[1]-mean[0],open=mean[2]-mean[0],v02=mean[4]-mean[0],
               waited=int(waited[0]),stable=int(again[0]),switch=int(again[1]),
               successful=int(success[1]),possible=int(opportunity[1]),
               simple_net=c['mse0'][1,0,-4:].mean(),simple_hold=c['mse0'][1,1,-4:].mean())
    for i,mode in enumerate(MODES):
        ans[mode+'_loss'] = mean[i]
        ans[mode+'_error'] = mse[:,i].mean()
        ans[mode+'_mac'] = c['mac'][:,i].mean()
        ans[mode+'_n'] = c['end'][:,i,-1].mean()
    for j,key in enumerate(('stable','switch')):
        ans[key+'_asked'] = int(ask[j,k:].sum())
        ans[key+'_accepted'] = int(take[j,k:].sum())
        ans[key+'_good'] = int((ask[j,k:] & (profit[j,k:]>0)).sum())
        ans[key+'_eligible'] = int(can[j,k:].sum())
    return ans


def report(rows):
    a = {name:np.asarray([r[name] for r in rows]) for name in rows[0]}
    n = len(rows)
    def interval(x):
        m = x.mean()
        se = x.std(ddof=1)/np.sqrt(n)
        radius = student.ppf(.975,n-1)*se
        p = 2*student.sf(abs(m)/se,n-1) if se else float(m==0)
        return dict(mean=m,low=m-radius,high=m+radius,p=p,positive=int((x>0).sum()),
                    by_series=x.reshape(3,-1).mean(1).tolist())
    out = {k:interval(a[k]) for k in PRIMARY+ACTIVE}
    def passed(group):
        running = 0.
        for i,k in enumerate(sorted(group,key=lambda k:out[k]['p'])):
            r = out[k]
            running = min(1.,max(running,r['p']*(len(group)-i)))
            r.update(holm=running,passed=bool(running<=.05 and r['low']>0 and
                                           sum(v>0 for v in r['by_series'])>=2))
        return all(out[k]['passed'] for k in group)
    main = passed(PRIMARY) and bool(a['successful'].sum()>=24)
    ok = passed(ACTIVE)
    guard = bool(a['simple_net'].mean()<=1.05*a['simple_hold'].mean())
    return dict(primary=main,practical=bool(ok and main and guard),guard=guard,tests=out,
                totals={k:int(x.sum()) for k,x in a.items() if x.dtype.kind=='i'},
                means={k:x.mean() for k,x in a.items() if x.dtype.kind=='f'})


def run(folder,smoke):
    import csv
    folder.mkdir(exist_ok=False)
    net = train(smoke)
    np.savez_compressed(folder/'controller.npz',**net)
    rows = []
    for i in range(3):
        for line in range(1 if smoke else 16):
            data = simulate(i,line,net,smoke)
            np.savez_compressed(folder/f'fork_{i}_{line:02}.npz',**data)
            rows.append(metrics(data))
            print(i,line,int(data['k']),rows[-1]['successful'],flush=True)
    with (folder/'lines.csv').open('x') as out:
        writer = csv.DictWriter(out,fieldnames=['series','line','K',*rows[0]])
        writer.writeheader()
        for i,row in enumerate(rows):
            j,h = divmod(i,1 if smoke else 16)
            with np.load(folder/f'fork_{j}_{h:02}.npz',allow_pickle=False) as rec:
                writer.writerow(dict(series=j,line=h,K=int(rec['k']),**row))
    result = report(rows)
    result.update(columns=COLUMNS,modes=MODES,price=RATE,smoke=smoke,numpy=np.__version__)
    (folder/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(result['primary'],result['practical'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--smoke',action='store_true')
    if not __debug__:
        raise SystemExit('Assertions required')
    args = parser.parse_args()
    run(args.folder,args.smoke)
