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



def balance(available, selected, gain):
    """Realised opportunity given a binary decision, without assuming foresight."""
    available = np.asarray(available, bool)
    selected = np.asarray(selected, bool)
    assert selected.shape == gain.shape == available.shape and np.isfinite(gain).all()
    assert not (selected & ~available).any()
    assert np.allclose(gain[~available],0,rtol=0,atol=1.e-12)
    taken = gain[selected]
    missed = gain[available & ~selected]
    return dict(n=int(gain.size), available=tally(available), taken=tally(selected),
                better=tally(taken>0), worse=tally(taken<0), same=tally(taken==0),
                missed=tally(missed>0), avoided=tally(missed<0),
                benefit=float(taken[taken>0].sum()), harm=float(-taken[taken<0].sum()),
                missed_gain=float(missed[missed>0].sum()),net=float(taken.sum()/gain.size))


MODES = ('stay','return','noise')
CONTROLS = ('w4','w12','w32','rule','shift')
CONTRASTS = [a+'_vs_from_'+b for a in MODES for b in MODES if a!=b]
PRACTICAL = ['all_vs_'+x for x in CONTROLS]+[x+'_vs_w32' for x in MODES]


def temporal(root):
    by_line = defaultdict(list)
    events = defaultdict(lambda:np.zeros(6,dtype=np.int64))
    for seed in range(1201301,1201314):
        z = read(root / f'line_{seed}.npz')
        paid = z['buy'].astype(bool)
        target = z['phase']
        assert paid.shape==target.shape==(2,96,224)
        assert np.all(paid.reshape(2,6,16,224).sum(2)==8)
        f = z['F']
        assert ((z['S']>=80)&(z['S']<=112)).all()
        assert np.array_equal(f,z['S']+z['d'])
        for a in (0,1):
            for i in range(2):
                assert np.array_equal(np.sort(z['d'][i,z['start'][i]==a]),np.repeat([4,12,24],16))
        step = np.arange(224)
        lag = step - f[...,None]
        post = (lag>=0)&(lag<76)
        assert tally(post)==2*96*76
        start = z['start'][...,None]
        moved = step>=z['S'][...,None]
        low = z['confidence']<.75
        assert z['action'].shape==(2,3,3,9,96,224) and z['width'].shape==(2,3,3,96,224)
        for key in ('action','width'):
            np.testing.assert_array_equal(z[key][:,2,0],z[key][:,2,2])
        for w,name in enumerate(('strong','weak','null')):
            row = {}
            widths,addresses,hits = [],[],[]
            for m,mode in enumerate(MODES):
                phase = (lag>=0)&(lag<16)&(m==2)
                a,b = [np.where(phase,z[k][:,2],z[k][:,w]) for k in ('A','B')]
                for part in (paid,~paid):
                    for tip in (a,b):
                        assert np.all(((tip==target)&part).reshape(2,6,16,224).sum(2)==6)
                role = start^(moved & ((m!=1)|(lag<0)))
                width = z['width'][:,w,m]
                actions = z['action'][:,w,m].swapaxes(0,1)
                assert np.isin(actions,[-1,0,1]).all() and np.all((actions!=-1)==paid)
                assert np.isin(width,[0,4,12,32]).all() and np.all((width!=0)==paid)
                used = actions==role
                advice = np.where(used,a,b)
                hit = advice[0]==target
                for j,earlier in enumerate(hits):
                    split = paid & (earlier!=hit)
                    prefix = (np.cumsum(split,axis=-1)-split)==0
                    assert np.array_equal(width[prefix],widths[j][prefix])
                    assert np.array_equal(actions[0,prefix],addresses[j][prefix])
                widths.append(width)
                addresses.append(actions[0])
                hits.append(hit)
                good = np.where(paid&low,advice,z['L'])==target
                coin = np.where(paid&low,.5*(a==target)+.5*(b==target),z['L']==target)
                row['coin_'+mode] = good[0].mean()-coin.mean()
                row['A_'+mode] = used[0,paid].mean()
                row['accuracy_'+mode] = good[0,post].mean()
                for j,other in enumerate(CONTROLS+tuple('from_'+k for k in MODES),1):
                    diff = good[0].astype(int)-good[j]
                    key = mode+'_vs_'+other
                    row[key] = diff[post].mean()
                    if j>=6 and w==0:
                        changed = z['width'][:,w,j-6]!=width
                        switch = actions[0]!=actions[j]
                        assert not (switch&~changed).any()
                        for tag,mask in (('all',post),('first16',post&(lag<16)),('last60',post&(lag>=16))):
                            events[tag+'_'+key]+=np.array([tally(mask),tally(paid&mask),tally(changed&mask),
                                                           tally(switch&mask),tally((diff>0)&mask),tally((diff<0)&mask)])
            zone = (lag>=16)&(lag<28)&paid
            row['stay_return_F'] = widths[0][zone].mean()-widths[1][zone].mean()
            for ctrl in CONTROLS:
                row['all_vs_'+ctrl] = np.mean([row[m+'_vs_'+ctrl] for m in MODES])
            by_line[name].append(row)
    est = {w:{k:estimate([r[k] for r in rows]) for k in rows[0]} for w,rows in by_line.items()}
    n = est['null']
    clean = bool(n['stay_return_F']['low90']>-1 and n['stay_return_F']['high90']<1 and
                 all(abs(n['coin_'+m]['mean'])<=.003 and .45<=n['A_'+m]['mean']<=.55 for m in MODES))
    def family(w,names):
        rows = holm({key:est[w][key] for key in names})
        for row in rows.values():
            row['passed'] = clean and row['passed']
        return all(r['passed'] for r in rows.values())
    main = family('strong',CONTRASTS)
    practical = family('strong',PRACTICAL)
    transfer = family('weak',CONTRASTS)
    columns = ('steps','paid','width','address','fixed','spoiled')
    for key in CONTRASTS:
        all_events = events['all_'+key]
        np.testing.assert_array_equal(events['first16_'+key]+events['last60_'+key],all_events)
        agree((all_events[-2]-all_events[-1])/all_events[0],est['strong'][key]['mean'])
    return dict(primary=main, practical=main and practical, null_ok=clean, transfer=transfer,
                meaningful=bool(main and all(est['strong'][k]['mean']>=.003 for k in CONTRASTS)),
                estimates=est,events={k:dict(zip(columns,x.tolist())) for k,x in events.items()})


def depth(root):
    by_line = defaultdict(list)
    events = defaultdict(list)
    movable = paired = missing = code_flips = synthetic_flips = 0
    for s in range(53001,53014):
        z = read(root / f'lock{s}.npz')
        raw = read(root / f'line{s}.npz')['totals']
        assert raw.shape==(2,64,3,5,3,4) and np.isfinite(raw).all()
        assert z['seed']==s
        np.testing.assert_array_equal(z['source'],s*1000+np.array([200,210]))
        assert np.all(raw[:,:,:,2:,0,3]==128)
        for channel in (3,4):
            agree(raw[:,:,:,channel,0],raw[:,:,:,2,0])
        agree(raw[...,2],raw[...,3]*.010*4*15/288)
        # Integrate the three copies before crediting a purchase.
        avg = raw.mean(axis=2)
        cost = (avg[...,:1,:]+avg[...,1:,:])/np.array([256,4224])[:,None]
        v = -cost[...,:3].sum(-1)
        g,f = v[:,:,0],v[:,:,1]
        decision = z['a']
        eligible = z['free']>z['global_bias']
        assert np.isin(decision,[0,1]).all() and np.all(decision<=eligible[...,None])
        agree(g[~eligible],f[~eligible])
        price = z['buy']
        np.testing.assert_array_equal(price,z['predicted']>0)
        np.testing.assert_array_equal(z['natural'][...,1],price)
        missing += tally(z['signal'][...,1])
        code_flips += tally(z['natural'].any(-1) & ~z['natural'].all(-1))
        synthetic_flips += tally(z['artificial'].any(-1) & ~z['artificial'].all(-1))
        a = np.where(decision,f,g)
        use_count = abs(z['x'][...,2]-z['x'][...,9])>=.10
        shuffled = g.copy()
        for w in range(2):
            mask = eligible[w]
            if mask.any():
                p = decision[w,mask].mean(axis=0)
                movable += tally((p>0)&(p<1))
                shuffled[w,mask] += p*(f-g)[w,mask]
        old = z['old']
        assert np.all((old==2)|(old==decision))
        archive = dict(G=a-g,F=a-f,count=a-np.where(use_count[...,None],f,g),permuted=a-shuffled)
        flags = price[:,:,:2]
        gain = v[:,:,2:]-a[:,:,None]
        p = v[:,:,2:4]
        b = np.where(flags,p,a[:,:,None])
        matched = .5*(flags[:,:,0].astype(int)-flags[:,:,1])*(p[:,:,0]-p[:,:,1])
        paired += tally(flags[:,:,0]!=flags[:,:,1])
        probes = dict(quality=p[:,:,0]-p[:,:,1],off=b-a[:,:,None],matched=matched/2)
        rule = (z['signal'][:,:,:2,0,None]>0)&np.array([False,True])
        practical = dict(G=b-g[:,:,None],P=b-p,old=b-np.where((old==2)[:,:,None],p,a[:,:,None]),
                         rule=b-np.where(rule,p,a[:,:,None]))
        for tag,stats in [('archive',archive),('probes',probes),('practical',practical)]:
            by_line[tag].append({k:float(x.mean()) for k,x in stats.items()})
        events['archive'].append((np.broadcast_to(eligible[...,None],g.shape),decision==1,f-g))
        for j,k in enumerate(('clean','shuffled','partial')):
            events[k].append((np.ones_like(g,bool),price[:,:,j],gain[:,:,j]))
            by_line['channels'].append((k,float((price[:,:,j]*gain[:,:,j]).mean())))
    ch = by_line.pop('channels')
    channels = {k:estimate([v for key,v in ch if key==k]) for k,_ in ch[:3]}
    results = {name:holm({key:estimate([r[key] for r in rows]) for key in rows[0]})
               for name,rows in by_line.items()}
    tab = {k:balance(*map(np.stack,zip(*xs))) for k,xs in events.items()}
    agree(tab['archive']['net'],results['archive']['G']['mean'])
    agree(.5*(tab['clean']['net']+tab['shuffled']['net']),results['probes']['off']['mean'])
    def passed(group):
        return all(r['passed'] for r in results[group].values())
    archive_ok,probes_ok = passed('archive') and movable>0,passed('probes') and paired>0
    both = archive_ok and probes_ok
    return dict(primary=both,archive=archive_ok,probes=probes_ok,replicated=results['archive']['G']['passed'],
                practical=bool(both and passed('practical') and results['practical']['G']['mean']>=.0001),
                families=results,events=tab,channels=channels,mixed_archive_groups=movable,
                differing_pairs=paired,missing=missing,code_flips=code_flips,artificial_flips=synthetic_flips)


def permute(base,alt,fee,status,chosen,delta):
    """Match direction, band and exact relative compute inside a single trajectory."""
    strata = defaultdict(list)
    for i,(a,b,c,h) in enumerate(zip(base,alt,fee,status,strict=True)):
        if a!=b:
            strata[i//96,int(a),int(b),int(c),bool(h)].append(i)
    prob = np.zeros(len(base))
    for ids in strata.values():
        prob[ids] = chosen[ids].mean()
    assert not (chosen&(base==alt)).any()
    agree(prob.sum(),chosen.sum())
    assert np.isclose(prob@fee,chosen.astype(float)@fee,rtol=0,atol=1.e-6)
    return (prob-chosen)*delta,(prob>0)&(prob<1)&chosen


def routing(root):
    cells = defaultdict(list)
    errors = np.zeros((4,2))
    for s in (53100001,54100001,55100001):
        for start in range(0,48,8):
            z = read(root / f'{s}_{start:02d}.npz')
            mask = z['kind']==1
            assert mask.shape==(8,4,72) and np.all(mask.sum(2)==24)
            dec = z['decision']
            assert dec.shape==(*mask.shape,11) and np.isin(dec,[0,1,2]).all()
            assert np.all(dec[...,6]==z['base']) and np.all(dec[...,7:10]==np.arange(3))
            assert np.all(dec[...,5]==np.where(z['allowed'],z['candidate'],z['base']))
            assert (z['forecast']>=0).all() and (z['forecast']<=[1.,1.,.5,.5]).all()
            for k in ('mse','cost','base','candidate','forecast','prior','allowed','decision','width'):
                cells[k].append(z[k][mask])
            own = np.take_along_axis(z['mse'],dec[...,:1],axis=-1)[...,0]
            for j in range(4):
                avail = z['kind']==j
                errors[j,0]+=own[avail].sum()
                errors[j,1]+=z['mse'][...,0][avail].sum()
    c = {name:np.concatenate(rows) for name,rows in cells.items()}
    act = c['decision']
    v,u,h = c['base'],c['candidate'],c['allowed']
    assert len(v)==13824 and not np.any(h&(u==v))
    fee = c['cost'].astype(float)
    err = c['mse'].astype(float)
    idx = np.arange(len(v))
    dc = fee[idx,u]-fee[idx,v]
    delta = err[idx,u]-err[idx,v]
    p,q,d,b = c['forecast'].T
    p0,q0,d0,b0 = c['prior'].T
    for j,(prob,risk,harm,benefit) in enumerate(((p,q,d,b),(p,q0,d,b),(p,q,d0,b0),(p0,q0,d0,b0))):
        should = prob*((1-risk)*benefit-risk*harm)-dc*.003/1.e6 > .00025
        np.testing.assert_array_equal(act[:,j],np.where(should,u,v))
    overhead = np.array([16090]*4+[15562,15259,14662,0,12288,12288,16090])
    loss = np.take_along_axis(err,act,axis=1)+.003*(np.take_along_axis(fee,act,axis=1)+overhead)/1.e6
    draws = np.random.default_rng([53100001,1302]).integers(48,size=(20000,3,48))
    draws += np.arange(3)[None,:,None]*48
    def score(y):
        pairs = y.reshape(144,96).mean(1)
        means = pairs.reshape(3,48).mean(1)
        boot = pairs[draws].mean((1,2))
        left,right = np.percentile(boot,[2.5,97.5])
        p = min(1.,2.*(1+min(tally(boot<=0),tally(boot>=0)))/20001.)
        return dict(mean=pairs.mean(),low=left,high=right,p=p,series_won=tally(means>0),by_series=means.tolist())
    names = ('N','noQ','noM','static','A','H','V','R','J','S','one')
    gains = {key:score(loss[:,j]-loss[:,0]) for j,key in enumerate(names) if j}
    pick = act[:,0]!=v
    perm,mixed = permute(v,u,dc,h,pick,delta)
    gains['permutation'] = score(perm)
    main = ('noQ','noM','permutation')
    extra = names[3:-1]
    evidence = {}
    for key in main:
        mask = mixed if key=='permutation' else act[:,names.index(key)]!=act[:,0]
        evidence[key] = dict(different=tally(mask),effective=tally(mask&(np.abs(delta)>1.e-10)))
    cover = {k:e['different']>=30 and e['effective']>=10 for k,e in evidence.items()}
    def passed(group):
        return all(r['passed'] for r in holm({k:gains[k] for k in group}).values())
    benefit = -delta-dc*.003/1.e6
    events = {k:balance(u[mask]!=v[mask],pick[mask],benefit[mask]) for k,mask in
              [('all',np.ones_like(v,bool)),('admitted',h),('declined',~h)]}
    extra_fee = float((overhead[0]-overhead[6])*.003/1.e6)
    agree(events['all']['net']-extra_fee,gains['V']['mean'])
    safety = (errors[:,0]<=1.05*errors[:,1]).tolist()
    primary = passed(main) and all(cover.values())
    practical = passed(extra) and primary and all(safety)
    return dict(primary=primary,practical=practical,gains=gains,effects=evidence,coverage=cover,
                safety=safety,events=events,extra_fee=extra_fee,severe=tally(pick&(delta>.1)),
                severe_loss=float(delta[pick&(delta>.1)].sum()),multi=tally(c['width']==2))


def recalc(roots):
    return {name:fn(Path(folder)/'results') for name,fn,folder in zip(
        ['D-routing-13','D-temporal-13','B-depth-13'],[routing,temporal,depth],roots,strict=True)}


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=4:
        raise SystemExit('python3 -B recheck.py ROUTE TIME DEPTH')
    print(json.dumps(recalc(sys.argv[1:]),indent=2,allow_nan=False))
