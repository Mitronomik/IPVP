"""Independent paired scoring from raw records, with no simulator or policy imports."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student


def read(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def holm(rows):
    order = sorted(rows,key=lambda name:rows[name]['p'])
    largest = 0.
    for i,name in enumerate(order):
        row = rows[name]
        largest = max(largest, min(1., (len(rows)-i)*row['p']))
        row.update(holm=largest, passed=bool(largest<=.05 and row['low']>0 and row.get('series_won',3)>=2))
    return rows


def estimate(sample):
    x = np.asarray(sample, float)
    assert x.shape==(13,) and np.all(np.isfinite(x))
    m, se = x.mean(), x.std(ddof=1)/np.sqrt(13)
    h, g = student.ppf([.975,.95],12)*se
    p = 2*student.sf(abs(m)/se,12) if se else float(m==0)
    return dict(mean=m, low=m-h, high=m+h, low90=m-g, high90=m+g, p=float(p),
                positive=int((x>0).sum()), paired=x.tolist())


def agree(a,b):
    if not np.allclose(a,b,rtol=0,atol=1e-10):
        raise ValueError(f'Controls differ: {a} versus {b}')


def tally(x):
    return int(np.count_nonzero(x))


def temporal_block(z):
    paid, target = z['buy'].astype(bool), z['phase']
    assert target.shape==paid.shape==(96,224)
    shape = (6,16,224)
    assert (paid.reshape(shape).sum(1)==8).all()
    assert ((z['S']>=80)&(z['S']<=112)).all()
    assert np.array_equal(z['F'],z['S']+z['d'])
    for addr in [0,1]:
        assert np.array_equal(np.sort(z['d'][z['start']==addr]),np.repeat([4,12,24],16))
    for tip in (z['A'],z['B']):
        for mask in (paid,~paid):
            assert (((tip==target)&mask).reshape(3,*shape).sum(2)==6).all()
    clock = np.arange(224)
    ds,df = clock-z['S'][:,None], clock-z['F'][:,None]
    post = (df>=0)&(df<76)
    phase = (ds>=0)&(df<0)
    act, width = z['action'],z['width']
    assert act.shape==(3,4,8,96,224) and width.shape==(3,4,96,224)
    assert np.all((act!=-1)==paid) and np.all((width!=0)==paid)
    assert np.isin(act,[-1,0,1]).all() and np.isin(width,[0,4,12,32]).all()
    low = z['confidence']<.75
    out = {}
    counts = {}
    for w,signal in enumerate(('strong','weak','null')):
        a, b = z['A'][w],z['B'][w]
        ax, wx = act[w], width[w]
        # Prior histories must match until the first informative payment has been acted on.
        signal_at = paid & (df>=0) & ((a==target)!=(b==target))
        prefix = (np.cumsum(signal_at,axis=1)-signal_at)==0
        for obs in (ax[:,0],wx):
            for i,j,zone in ((1,2,prefix),(0,1,ds<=0)):
                assert np.array_equal(obs[i,zone],obs[j,zone])
        row = {}
        for tag,i,j,delta in [('stable_stay_S',0,1,ds),('stable_return_S',0,2,ds),('stay_return_F',1,2,df)]:
            use = paid & (delta>=16)&(delta<28)
            row[tag] = wx[i,use].mean()-wx[j,use].mean()
        for m,name in enumerate(('stable','stay','return','noise')):
            a1,b1 = a,b
            if m==3:
                a1,b1 = [np.where(phase,z[tag][-1],z[tag][w]) for tag in ('A','B')]
            swap = [False,ds>=0,phase,False][m]
            address = z['start'][:,None]^swap
            used = ax[m]==address
            tip = np.where(used,a1,b1)
            correct = np.where(paid&low,tip,z['L'])==target
            coin = np.where(paid&low,(.5*(a1==target)+.5*(b1==target)),z['L']==target)
            row['coin_'+name] = correct[0].mean()-coin.mean()
            row['A_'+name] = used[0,paid].mean()
            if m not in (1,2):
                continue
            for index,other in enumerate(('net','w4','w12','w32','rule','shift','paired','one')):
                diff = correct[0].astype(int)-correct[index]
                row[name+'_vs_'+other] = diff[post].mean()
            if w==0:
                donor = wx[3-m]
                changed = wx[m]!=donor
                moved = ax[m,0]!=ax[m,7]
                assert not np.any(moved & ~changed)
                for d in (0,4,12,24):
                    keep = post if not d else post & (z['d'][:,None]==d)
                    counts[name+'_'+str(d)] = [tally(arr&keep) for arr in
                        (post,paid,changed,moved,diff>0,diff<0)]
        for other in ('w4','w12','w32','rule','shift'):
            row['both_vs_'+other] = .5*(row['stay_vs_'+other]+row['return_vs_'+other])
        out[signal]=row
    return out,counts


def temporal(root):
    data = defaultdict(list)
    counters = defaultdict(lambda:np.zeros(6,dtype=int))
    for seed in range(941201,941214):
        blocks=[]
        for k in (seed,seed+20000):
            block,n = temporal_block(read(root/f'events_{k}.npz'))
            blocks.append(block)
            for key,nums in n.items():
                counters[key]+=nums
        for w in block:
            data[w].append({key:np.mean([b[w][key] for b in blocks]) for key in block[w]})
    cols = ('steps','paid','width','address','fixed','spoiled')
    summary = {k:dict(zip(cols,v.tolist())) for k,v in counters.items()}
    est = {w:{k:estimate([s[k] for s in rows]) for k in rows[0]} for w,rows in data.items()}
    n = est['null']
    clean = all(abs(n['coin_'+w]['mean'])<=.003 and abs(n['A_'+w]['mean']-.5)<=.05
                for w in ('stable','stay','return','noise'))
    clean = bool(clean and all(n[k]['low90']>-1 and n[k]['high90']<1 for k in
                              ('stable_stay_S','stable_return_S','stay_return_F')))
    def family(w,names):
        rows = holm({key:est[w][key] for key in names})
        return clean and all(r['passed'] for r in rows.values())
    main = ('stay_vs_one','return_vs_one')
    primary = family('strong',main)
    transfer = family('weak',main)
    practical = family('strong',[k for k in est['strong'] if k.startswith('both_vs_')])
    meaningful = primary and all(est['strong'][k]['mean']>=.003 for k in main)
    for k in main:
        row = summary[k.split('_')[0]+'_0']
        agree((row['fixed']-row['spoiled'])/row['steps'],est['strong'][k]['mean'])
    return dict(null_ok=clean,primary=primary,meaningful=meaningful,transfer=transfer,
                practical=primary and practical,estimates=est,events=summary)

def depth(root):
    groups = defaultdict(list)
    col = ('histories','G','F','P','positive_P','negative_P','zero_P','missed','constant_lines')
    counts = defaultdict(lambda:np.zeros(len(col),dtype=int))
    grid=np.array([k/500 for k in range(-50,51)])
    for seed in range(52001,52014):
        z=read(root/f'line{seed}.npz')
        lock=read(root/f'lock{seed}.npz')
        for field in ('totals','paid','probe_score','probe_delta','digest'):
            assert field not in lock
        for key in lock:
            np.testing.assert_array_equal(z[key],lock[key])
        model=read(root/f'model{seed}.npz')
        b=model['global_bias'].item()
        candidate=grid[grid>=b]
        assert candidate[0]==b
        score=z['recent_score'].astype(float)
        observed=z['recent_paid_delta']
        assert np.all(observed[score<=b]==0)
        values=np.stack([((score>v)*observed).sum(-1) for v in candidate])
        np.testing.assert_array_equal(candidate[values.argmax(0)],z['free'])
        # Validate neural choices from the frozen outputs and learned calibration shifts.
        adj=z['raw']+model['split_shift']
        def pred(values):
            costs=values.reshape(3,48,2,-1)
            if costs.shape[-1]==3:
                costs=costs[...,1:]+costs[...,:1]
            return np.where((z['free']==b)[...,None],0.,costs[:,:,0]),costs[:,:,1]
        dec=z['decision']
        for i,raw in [(0,adj),(2,z['raw']),(3,z['direct']+model['joint_shift'])]:
            f,p=pred(raw)
            gated=np.argmax(np.stack([np.zeros_like(p),f,p]),axis=0)
            np.testing.assert_array_equal(gated,dec[...,i])
            if i==0:
                np.testing.assert_array_equal(f>0,dec[...,1])
        np.testing.assert_array_equal(dec[...,4],2*(z['past']>0))
        assert not np.any(dec[...,5][...,0])
        t=z['totals']
        assert t.shape==(3,48,3,3,3,4)
        assert np.all(np.isfinite(t))
        assert (t[:,:,:,2,0,3]==128).all()
        agree(t[...,2],t[...,3]*.010*4*15/288)
        net,off=dec[...,0],dec[...,1]
        allowed=net==2
        # Integrate the three possible futures before counting changes.
        cost=t.mean(2)[...,:3].sum(-1)
        value=-(cost[...,:1]+cost[...,1:])/np.array([256,4224])
        def pick(actions):
            return np.take_along_axis(value,actions[:,:,None,:],axis=2).squeeze(2)
        actual,without=pick(net),pick(off)
        diff=value[:,:,2]-without
        agree(allowed*diff,actual-without)
        rho=allowed.mean(axis=1,keepdims=True)
        chance=(allowed-rho)*diff
        for i,w in enumerate(('base','held','mix')):
            for j,h in enumerate((128,4096)):
                d=diff[i,:,j]
                c=allowed[i,:,j]
                key=f'{w}_{h}'
                counts[key]+=[len(c),tally(net[i,:,j]==0),tally(net[i,:,j]==1),tally(c),
                              tally(c&(d>0)),tally(c&(d<0)),tally(c&(d==0)),tally(~c&(d>0)),
                              int(c.all() or not c.any())]
                groups[key].append(dict(off=(c*d).mean(),permuted=chance[i,:,j].mean()))
        contrasts=dict(off=actual-without,permuted=chance,G=actual-value[:,:,0],
                       F=actual-value[:,:,1],P=actual-value[:,:,2],old=actual-pick(dec[...,4]),
                       simple=actual-pick(dec[...,5]),cold=actual-pick(dec[...,2]),
                       joint=actual-pick(dec[...,3]))
        groups['main'].append({name:a[:2].mean() for name,a in contrasts.items()})
    est={k:{field:estimate([x[field] for x in rows]) for field in rows[0]} for k,rows in groups.items()}
    tab={name:dict(zip(col,c.tolist())) for name,c in counts.items()}
    mixed=sum(13-v['constant_lines'] for k,v in tab.items() if not k.startswith('mix'))
    def wins(names):
        return all(r['passed'] for r in holm({key:est['main'][key] for key in names}).values())
    primary=wins(['off','permuted']) and mixed>0
    practical=wins(['G','F','P','old','simple']) and primary and est['main']['G']['mean']>=.0001
    return dict(primary=primary,practical=practical,mixed_cells=mixed,events=tab,estimates=est)


def route_files(root,series,size):
    records=defaultdict(list)
    for s in series:
        for i in range(0,size,8):
            z=read(root/f'{s}_{i:02d}.npz')
            mask=z['kind']==1
            assert np.all(mask.sum(axis=(1,2))==96)
            offered=z['candidate']!=z['base']
            assert not (z['allowed']&~offered).any()
            assert np.array_equal(z['decision'][...,5],z['base'])
            assert np.array_equal(z['decision'][...,4],np.where(z['allowed'],z['candidate'],z['base']))
            for name in ['mse','cost','decision','q','p','d','b','base','candidate','allowed','qcal']:
                records[name].append(z[name][mask])
            # Cap on extra approvals is per library, including non-pair windows.
            idx=np.indices(z['base'].shape)
            c=z['cost'][*idx,z['candidate']].astype(float)-z['cost'][*idx,z['base']]
            def permitted(q):
                return z['p']*((1-q)*z['b']-q*z['d'])-.003*c/1.e6 > .00025
            for j,q in enumerate((z['q'],.5,z['qcal'],z['q0'])):
                np.testing.assert_array_equal(z['decision'][...,j],np.where(
                    permitted(q)&z['allowed'],z['candidate'],z['base']))
            request=offered&~z['allowed']&permitted(z['q'])
            within=request&(np.cumsum(request,axis=-1)<=3)
            np.testing.assert_array_equal(z['decision'][...,9],np.where(
                within,z['candidate'],z['decision'][...,0]))
    r={k:np.concatenate(seq) for k,seq in records.items()}
    at=np.arange(len(r['base']))
    for k in ('mse','cost'):
        r['delta_'+k]=r[k][at,r['candidate']].astype(float)-r[k][at,r['base']]
    return r


def rates(r):
    delta=r['delta_mse']
    index=(r['base'],r['candidate'])
    n=np.zeros((3,3),int)
    harm=n.copy()
    np.add.at(n,index,r['allowed']&(abs(delta)>1e-10))
    np.add.at(harm,index,r['allowed']&(delta>1e-10))
    return (harm+1.)/(n+2.)


def chance(r,possible,chosen):
    groups=defaultdict(list)
    for j in np.flatnonzero(possible):
        groups[j//96,r['base'][j],r['candidate'][j],r['delta_cost'][j]].append(j)
    prob=np.zeros(len(chosen))
    assert not (chosen&~possible).any()
    for ids in groups.values():
        prob[ids]=np.mean(chosen[ids])
    agree(np.dot(prob,r['delta_cost']),np.dot(chosen.astype(float),r['delta_cost']))
    movable=(prob>0)&(prob<1)&chosen
    return (prob-chosen)*r['delta_mse'],tally(movable),tally(movable&(abs(r['delta_mse'])>1e-10))


def routing(root):
    table=rates(route_files(root,[48100001],32))
    r=route_files(root,[50100001,51100001,52100001],112)
    h,base,candidate,dec=(r[k] for k in ('allowed','base','candidate','decision'))
    exists=base!=candidate
    np.testing.assert_array_equal(r['qcal'],np.where(exists,table[base,candidate],0.))
    delta=r['delta_mse']
    fee=r['delta_cost']*.003/1.e6
    worse=delta>1e-10
    better=delta< -1e-10
    changed=worse|better
    err=(r['q']-worse)**2
    def cases(mask):
        obs=mask&changed
        return dict(total=tally(mask),better=tally(mask&better),worse=tally(mask&worse),
                    unchanged=tally(mask&~changed),brier=float(err[obs].mean()) if obs.any() else None,
                    improve_mse=float(-delta[mask&better].sum()),harm_mse=float(delta[mask&worse].sum()),
                    extra_cost=float(fee[mask].sum()),net_if_taken=float((-delta-fee)[mask].sum()))
    assert len(base)==32256
    bypass=dec[:,9]!=dec[:,0]
    rejected=exists&~h
    counts={k:cases(mask) for k,mask in dict(all=exists,accepted=h,rejected=rejected,
            veto=h&(dec[:,0]==base),kept=dec[:,0]!=base,bypass=bypass).items()}
    assert counts['all']['total']==counts['accepted']['total']+counts['rejected']['total']
    draws=np.random.default_rng([50100001,1202]).integers(112,size=(20000,3,112))
    draws+=np.array([0,112,224])[None,:,None]
    def report(gain):
        paired=gain.reshape(336,96).mean(-1)
        means=paired.reshape(3,112).mean(1)
        boot=paired[draws].mean((1,2))
        left,right=np.percentile(boot,[2.5,97.5])
        p=min(1.,2.*(1+min(tally(boot<=0),tally(boot>=0)))/20001.)
        return dict(mean=paired.mean(),low=left,high=right,p=p,series_won=tally(means>0))
    overhead=np.array([15562]*4+[15259,14662,0,12288,12288,15562])
    mse=np.take_along_axis(r['mse'],dec,axis=1)
    cost=np.take_along_axis(r['cost'],dec,axis=1)
    loss=mse+(cost+overhead)*.003/1e6
    primary,practical,covered={},{},{}
    support=counts['accepted']
    covered['forecast']=min(support[k] for k in ('better','worse','unchanged'))>=50
    for j,(key,q) in enumerate([('half',.5),('cal',r['qcal'])],start=1):
        err_alt=(q-worse)**2
        primary['forecast_'+key]=report((err_alt-err)*h*changed)
        primary['action_'+key]=report(loss[:,j]-loss[:,0])
        diff=dec[:,j]!=dec[:,0]
        covered[key]=tally(diff)>=30 and tally(diff&changed)>=10
    for j,key in enumerate(('H','V','R','J','S'),start=4):
        practical[key]=report(loss[:,j]-loss[:,0])
    diff,m,e=chance(r,h,dec[:,0]!=base)
    practical['permutation']=report(diff)
    by,mx,ex=chance(r,rejected,bypass)
    p=all(a['passed'] for a in holm(primary).values()) and all(covered.values())
    q=all(a['passed'] for a in holm(practical).values()) and m>=30 and e>=10
    guard=[]
    for kind in range(4):
        u,v=[],[]
        for s in [50100001,51100001,52100001]:
            for i in range(0,112,8):
                with np.load(root/f'{s}_{i:02d}.npz',allow_pickle=False) as z:
                    rows=z['kind']==kind
                    val=z['mse'][rows]
                    a=z['decision'][rows][:,0]
                    u.extend(val[np.arange(len(a)),a])
                    v.extend(val[:,0])
        guard.append(bool(np.mean(u)<=1.05*np.mean(v)))
    q=bool(q and all(guard))
    advantage=report(loss[:,0]-loss[:,9])
    agree(advantage['mean'],counts['bypass']['net_if_taken']/len(base))
    return dict(primary=p,practical=p and q,practical_family=q,covered=covered,
                main=primary,controls=practical,events=counts,calibration=table.tolist(),
                extra=advantage,extra_permutation=report(by),movable=m,effective=e,
                extra_movable=mx,extra_effective=ex)


def recalc(roots):
    return {name:fn(Path(folder)/'results') for name,fn,folder in zip(
        ['D-routing-12','D-temporal-12','B-depth-12'],[routing,temporal,depth],roots,strict=True)}


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=4:
        raise SystemExit('python3 -B recheck.py ROUTE TIME DEPTH')
    print(json.dumps(recalc(sys.argv[1:]),indent=2,allow_nan=False))
