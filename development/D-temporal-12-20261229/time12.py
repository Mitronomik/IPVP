"""D-temporal-12. Swap selected recommendation lengths across matched futures."""
import argparse
import json
from pathlib import Path
import platform
import sys
import numpy as np
import scipy
from scipy.stats import t as student
import torch

ROOT = Path(__file__).resolve().parents[1]
ELEVEN = ROOT/'D-temporal-11-20261229'
if not ELEVEN.exists():
    ELEVEN = ROOT/'time11'
sys.path.insert(0,str(ELEVEN))
import time11 as prev

ten, nine, eight, old, prior = prev.ten, prev.nine, prev.eight, prev.old, prev.prior
T, N = 224, 96
WORLDS = prev.WORLDS
MODES = ('stable', 'stay', 'return', 'noise')
POLICIES = ('net','w4','w12','w32','rule','shift','paired','one')
DURATIONS = (4,12,24)
SEEDS = tuple(range(941201,941214))
DONOR = [0,2,1,3]


def events(seed, gate):
    # Reuse the validated generator with longer streams. Do not change
    # the distinct 12-command horizon used for the base prediction.
    modules = (nine,eight,eight.prev,old)
    saved = [m.T for m in modules]
    try:
        for m in modules:
            m.T = T
        d = nine.worlds(seed,gate,N)
    finally:
        for m,value in zip(modules,saved):
            m.T = value
    rng = prior.rng(seed,1201)
    duration = np.empty(N//16,dtype=np.int16)
    for a in range(2):
        duration[d['start'][::16]==a] = rng.permutation(DURATIONS)
    d['d'] = np.repeat(duration,16)
    d['F'] = d['S']+d['d']
    assert np.all(d['F']+76<=T) and np.all(d['buy'].reshape(-1,16,T).sum(1)==8)
    return d


def controls(d):
    moved = np.arange(T)>=d['S'][:,None]
    brief = moved & (np.arange(T)<d['F'][:,None])
    zero = np.zeros_like(brief)
    roles = d['start'][:,None] ^ np.stack((zero,moved,brief,zero))
    def tips(label):
        source = d[label]
        x = np.repeat(source[:,None],4,axis=1)
        x[:,3] = np.where(brief,source[-1],source)
        return x
    return roles, tips('A'), tips('B')


def rule(history):
    z = [history[:,-k:].sum(1) for k in ten.WIDTHS]
    return np.where((z[0]*z[1]>0)&(z[0]*z[2]<0),4,32)


@torch.no_grad()
def step(net,buf,tie):
    # History axes: updating policy, flattened (world, mode, paid), last 32 payments.
    size = len(tie)
    toss = np.tile(tie,12)
    x, rec = ten.inputs(buf[0],toss)
    idx = ten.symmetric(net,torch.from_numpy(x)).argmax(1).numpy()
    width = ten.WIDTHS[idx].reshape(3,4,size)
    donor = width[:,DONOR].ravel()
    shuffled = np.roll(width.reshape(-1,8),4,axis=1).ravel()
    lengths = np.stack([width.ravel(),*[np.full_like(idx,k) for k in ten.WIDTHS],
                        rule(buf[4]),shuffled,donor])
    back = buf[:,:,::-1].cumsum(axis=2)
    totals = np.take_along_axis(back,(lengths-1)[...,None],axis=-1)[...,0]
    addr = np.where(totals==0,toss,totals<0).astype(np.int8)
    assert np.array_equal(addr[0],rec[np.arange(len(idx)),idx])
    one = np.take_along_axis(back[0],(donor-1)[:,None],axis=1)[:,0]
    one = np.where(one==0,toss,one<0).astype(np.int8)
    return np.vstack((addr,one)).reshape(8,3,4,size),width


def first(mask):
    return np.where(mask.any(-1),mask.argmax(-1),mask.shape[-1])


def fork_time(d):
    a,b,y = d['A'],d['B'],d['phase']
    return first(d['buy'] & (np.arange(T)>=d['F'][:,None]) & ((a==y)!=(b==y)))


def evaluate(d,net):
    role,a,b = controls(d)
    cut = fork_time(d)
    buf = np.zeros((7,12*N,32),np.int8)
    actions = np.full((3,4,8,N,T),-1,dtype=np.int8)
    widths = np.zeros((3,4,N,T),np.int8)
    for t in range(T):
        j = np.flatnonzero(d['buy'][:,t])
        index = (j+N*np.arange(12)[:,None]).ravel()
        history = buf[:,index]
        same = t<=cut[:,j]
        own = history[0].reshape(3,4,len(j),32)
        assert np.array_equal(own[:,1][same],own[:,2][same])
        action,width = step(net,history,d['coin'][j,t])
        actions[:,:,:,:,t][:,:,:,j] = action.transpose(1,2,0,3)
        widths[:,:,:,t][:,:,j] = width
        obs = np.where(action[:7]==role[:,j,t],a[:,:,j,t],b[:,:,j,t])
        z = ten.evidence(action[:7],d['confidence'][j,t]<.75,obs==d['phase'][j,t])
        buf[:,index,:-1] = buf[:,index,1:]
        buf[:,index,-1] = z.reshape(7,-1)
    assert np.all((actions>=0)==d['buy']) and (actions<2).all()
    assert np.all((widths>0)==d['buy']) and np.isin(widths,(0,4,12,32)).all()
    for v in (actions[:,:,0], widths):
        before = np.arange(T)<=d['S'][:,None]
        assert np.array_equal(v[:,0][:,before],v[:,1][:,before])
        same = np.arange(T)<=cut[...,None]
        assert np.array_equal(v[:,1][same],v[:,2][same])
    for m in (0,3):
        for p in (6,7):
            assert np.array_equal(actions[:,m,0],actions[:,m,p])
    d.update(action=actions,width=widths)


def diagnostics(d,w,mask):
    # All times in payments AFTER the first distinct feedback. The first
    # possible response has lag 1. Nonresponses are counted, never imputed.
    cut = fork_time(d)[w]
    paid = d['buy']
    later = mask & paid & (np.arange(T)>cut[:,None])
    out = dict(no_info=int((cut>=d['F']+76).sum()),never_info=int((cut>=T).sum()))
    for key,v in [('width',d['width'][w]),('address',d['action'][w,:,0])]:
        reacted = later & (v[1]!=v[2])
        where = first(reacted)
        ids = np.flatnonzero(where<T)
        out[key+'_responded'] = len(ids)
        out[key+'_lag_sum'] = int(later.cumsum(1)[ids,where[ids]].sum())
        out[key+'_missed_after_info'] = N-out['no_info']-len(ids)
    return out


def summarize(d):
    role,a,b = controls(d)
    paid = d['buy']
    post = (np.arange(T)>=d['F'][:,None]) & (np.arange(T)<d['F'][:,None]+76)
    delay = (np.arange(T)>=d['S'][:,None]+16) & (np.arange(T)<d['S'][:,None]+28)
    late = (np.arange(T)>=d['F'][:,None]+16) & (np.arange(T)<d['F'][:,None]+28)
    assert post.sum()==N*76 and all(2*(mask&paid).sum()==mask.sum() for mask in [post,delay,late])
    def correct(tip):
        return eight.answers(d,tip)==d['phase']
    rows = []
    for w,world in enumerate(WORLDS):
        info = diagnostics(d,w,post)
        for m,mode in enumerate(MODES):
            addr = d['action'][w,m]
            pick = addr==role[m]
            good = correct(np.where(pick,a[w,m],b[w,m]))
            coin = (correct(a[w,m]).mean()+correct(b[w,m]).mean())*.5
            widths = d['width'][w,m]
            charged = post & paid
            lagged = paid & delay
            x = np.where(charged,np.arange(T),-1)
            prev_paid = np.maximum.accumulate(x,axis=1)
            last = np.roll(prev_paid,1,axis=1)
            last[:,0] = -1
            switches = charged & (last>=0) & (~pick[0]) & np.take_along_axis(pick[0],last,axis=1)
            counts = dict(missed_A=int((~(pick[0]&charged).any(1)).sum()),
                          unnecessary=int(switches.sum()),steps=int(post.sum()),payments=int(charged.sum()),
                          width_changed=int((charged & (widths!=d['width'][w,DONOR[m]])).sum()),
                          same_address=int((charged & (addr[0]==addr[-1])).sum()),
                          fixed=int((post & good[0] & ~good[-1]).sum()),
                          spoiled=int((post & ~good[0] & good[-1]).sum()))
            assert counts['fixed']+counts['spoiled']<=counts['payments']-counts['same_address']
            fields = dict(world=world,mode=mode,**counts,**info,
                          width=widths[charged].mean(),width_S=widths[lagged].mean(),
                          width_F=widths[late&paid].mean(),A_post=pick[0,charged].mean(),
                          A_S=pick[0,lagged].mean(),A_all=pick[0,paid].mean(),
                          net_S=good[0,delay].mean(),coin_gain=good[0].mean()-coin)
            for i,name in enumerate(POLICIES):
                fields['post_'+name] = good[i,post].mean()
                fields['all_'+name] = good[i].mean()
            for duration in DURATIONS:
                match = post & (d['d'][:,None]==duration)
                fields['one_gain_d'+str(duration)] = good[0,match].mean()-good[-1,match].mean()
            rows.append(fields)
    return rows


def line(seed,blocks):
    assert len(blocks)==2
    data = {}
    for a,b in zip(*blocks):
        assert a['world']==b['world'] and a['mode']==b['mode']
        data[a['world'],a['mode']] = {k:(a[k]+b[k])/2 for k in a if k not in ('world','mode')}
    out = []
    for w in WORLDS:
        a,b,c,n = [data[w,m] for m in MODES]
        row = dict(seed=seed,world=w,stable_stay_S=a['width_S']-b['width_S'],
                   stable_return_S=a['width_S']-c['width_S'],stay_return_F=b['width_F']-c['width_F'])
        for m,k in zip(MODES,(a,b,c,n)):
            row['coin_'+m] = k['coin_gain']
            row['A_'+m] = k['A_all']
            for control in POLICIES[1:]:
                row[m+'_vs_'+control] = k['post_net']-k['post_'+control]
            row[m+'_accuracy'] = k['post_net']
        for control in POLICIES[1:6]:
            row['both_vs_'+control] = (row['stay_vs_'+control]+row['return_vs_'+control])/2
            row['stable_all_vs_'+control] = a['all_net']-a['all_'+control]
        out.append(row)
    return out


def estimate(x):
    n = len(x)
    mean = float(np.mean(x))
    se = float(np.std(x,ddof=1)/np.sqrt(n))
    w,w90 = student.ppf([.975,.95],n-1)*se
    p = float(2*student.sf(abs(mean/se),n-1)) if se else float(mean==0)
    return dict(mean=mean,low=mean-w,high=mean+w,low90=mean-w90,high90=mean+w90,p=p,
                positive=int(np.sum(np.array(x)>0)))


def holm(stats,fields,clean):
    result = {}
    maximum = 0.
    for i,k in enumerate(sorted(fields,key=lambda name:stats[name]['p'])):
        maximum = min(1.,max(maximum,(len(fields)-i)*stats[k]['p']))
        result[k] = dict(p_holm=maximum,passed=bool(clean and maximum<=.05 and stats[k]['low']>0))
    return result


def summarize_lines(lines):
    worlds = {}
    for world in WORLDS:
        subset = [row for row in lines if row['world']==world]
        worlds[world] = dict(estimates={k:estimate([row[k] for row in subset]) for k in subset[0]
                                         if k not in ('seed','world')})
    z = worlds['null']['estimates']
    clean = all(abs(z['coin_'+m]['mean'])<=.003 and abs(z['A_'+m]['mean']-.5)<=.05 for m in MODES)
    clean = bool(clean and all(z[k]['low90']>-1 and z[k]['high90']<1
                               for k in ('stable_stay_S','stable_return_S','stay_return_F')))
    fields = ['stay_vs_one','return_vs_one']
    for w in WORLDS[:2]:
        stats = worlds[w]['estimates']
        family = holm(stats,fields,clean)
        success = all(x['passed'] for x in family.values())
        worlds[w].update(contrasts=family,primary=success,
                         meaningful=bool(success and all(stats[k]['mean']>=.003 for k in fields)),
                         lower_above_target=bool(success and all(stats[k]['low']>.003 for k in fields)))
    practical = holm(worlds['strong']['estimates'],['both_vs_'+p for p in POLICIES[1:6]],clean)
    strong = worlds['strong']
    return dict(worlds=worlds,null_ok=clean,primary=strong['primary'],meaningful=strong['meaningful'],
                transfer=worlds['weak']['primary'],practical_contrasts=practical,
                practical=strong['primary'] and all(x['passed'] for x in practical.values()))


def run(folder,check=False,smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not check:
        folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,lines,source = [],[],[]
    keys = [949901,949902] if smoke else SEEDS
    for i,seed in enumerate(keys):
        gate,net,entry = prev.inputs(i)
        blocks = []
        for offset in prev.OFFSETS:
            block = seed+offset
            d = events(block,gate)
            evaluate(d,net)
            ten.archive(folder/f'events_{block}.npz',d,check)
            source.append(dict(seed=seed,block=block,events=old.digest(d),**entry))
            by_world = summarize(d)
            blocks.append(by_world)
            for item in by_world:
                rows.append(dict(seed=seed,block=block,**item))
        lines.extend(line(seed,blocks))
        print(seed,'verified' if check else 'complete',flush=True)
    for name,data in [('inputs',source),('lines',lines),('blocks',rows)]:
        nine.write_table(folder/(name+'.csv'),data,check)
    summary = summarize_lines(lines)
    versions = dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                    scipy=scipy.__version__,threads=torch.get_num_threads(),machine=platform.machine(),
                    seeds=keys,smoke=smoke,time11_sha256=eight.sha(ELEVEN/'time11.py'),
                    time10_sha256=eight.sha(prev.TEN/'time10.py'),time9_sha256=eight.sha(ten.NINE/'time9.py'))
    for file,value in [('versions',versions),('summary',summary)]:
        path = folder/(file+'.json')
        text = json.dumps(value,indent=2,allow_nan=False)+'\n'
        if check:
            assert path.read_text()==text
        else:
            with path.open('x') as out:
                out.write(text)
    print({k:v for k,v in summary.items() if k not in ('worlds','practical_contrasts')})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    run(args.out,args.check,args.smoke)
