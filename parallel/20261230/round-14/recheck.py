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
        row.update(holm=largest, passed=bool(largest<=.05 and row['low']>row.get("target",0) and row.get('series_won',3)>=2))
    return rows


def estimate(sample,n=13):
    x = np.asarray(sample, float)
    assert x.shape==(n,) and np.all(np.isfinite(x))
    m, se = x.mean(), x.std(ddof=1)/np.sqrt(n)
    h, g = student.ppf([.975,.95],n-1)*se
    p = 2*student.sf(abs(m)/se,n-1) if se else float(m==0)
    return dict(mean=m, low=m-h, high=m+h, low90=m-g, high90=m+g, p=float(p),
                positive=int((x>0).sum()), paired=x.tolist())


def agree(a,b):
    if not np.allclose(a,b,rtol=0,atol=1e-10):
        raise ValueError(f'Controls differ: {a} versus {b}')


def tally(x):
    return int(np.count_nonzero(x))




def fits(rows):
    family = holm(rows)
    return all(x['passed'] for x in family.values())


def life(root):
    # This independent reader uses only the raw numerical ledger.
    store = defaultdict(list)
    modes = ('net','hold','open','slow','v02')
    for s in range(3):
        for i in range(16):
            d = read(root / f'fork_{s}_{i:02}.npz')
            k = int(d['k'])
            assert 8<=k<=12
            np.testing.assert_array_equal(d['ids'],[2026122902+s,2026123021+s,i])
            a = d['records']
            assert a.shape==(2,5,20,22) and np.isfinite(a).all()
            assert np.all(a[...,7]<=3400000)
            np.testing.assert_array_equal(a[0,:,:k],a[1,:,:k])
            np.testing.assert_array_equal(d['weights'][0,:,:k+1],d['weights'][1,:,:k+1])
            actual = a[...,11].copy()
            actual[1,:,k:] = a[1,:,k:,12]
            loss = actual + a[...,7]*5.e-10
            for j,name in enumerate(modes):
                store[name+'_mse'].append(actual[:,j].mean())
                store[name+'_mac'].append(a[:,j,:,7].mean())
                store[name+'_n'].append(a[:,j,-1,6].mean())
                if j:
                    store[name].append((loss[:,j]-loss[:,0]).mean())
            store['early'].append((loss[0,2,:k]-loss[0,0,:k]).mean())
            store['later'].append((loss[1,1,k:]-loss[1,0,k:]).mean())
            for j,key in enumerate(('simple_net','simple_hold')):
                store[key].append(a[1,j,-4:,11].mean())
            net = a[:,0]
            eligible = net[...,0]<12
            np.testing.assert_array_equal(eligible,net[...,1])
            search = net[...,2].astype(bool)
            np.testing.assert_array_equal(search,eligible&(net[...,15]>0))
            np.testing.assert_array_equal(net[...,6],net[...,0]+3*search*net[...,3])
            agree(net[...,7],net[...,5]+net[...,8]*search+160)
            gain = net[...,13]-net[...,14]-net[...,8]*5.e-10
            agree(actual[:,0],np.where(search,net[...,14],net[...,13]))
            prior = slice(k-2,k)
            recent = slice(k,k+4)
            wait = bool(eligible[1,prior].all() and not search[1,prior].any())
            store['waited'].append(int(wait))
            for m,name in enumerate(('stable','switch')):
                store[name].append(int(wait and search[m,recent].any()))
                store[name+'_asked'].append(tally(search[m,k:]))
                store[name+'_accepted'].append(tally(net[m,k:,4]))
                store[name+'_good'].append(tally(search[m,k:]&(gain[m,k:]>0)))
                store[name+'_eligible'].append(tally(eligible[m,k:]))
            store['resume'].append(store['switch'][-1]-store['stable'][-1])
            paid_off = eligible[1,recent] & (gain[1,recent]>0)
            good_prior = bool(eligible[1,prior].all() and (gain[1,prior]<0).all())
            store['possible'].append(int(good_prior and paid_off.any()))
            store['successful'].append(int(wait and good_prior and (search[1,recent]&paid_off).any()))
            store['ever_available'].append(int(eligible[1,k]))
            store['fresh_chance'].append(int(paid_off.any()))
            store['useful_attempts'].append(tally(paid_off))
            store['slots'].append(tally(eligible[1,recent]))
            store['net_early_growth'].append(tally(net[1,:k,4]))
    tests = {}
    counts = {k:int(sum(v)) for k,v in store.items() if isinstance(v[0],int)}
    def family(keys):
        for key in keys:
            x = np.asarray(store[key])
            tests[key] = estimate(x,48)
            tests[key]['series_won'] = tally(x.reshape(3,16).mean(1)>0)
        return fits({k:tests[k] for k in keys})
    main = family(('early','resume','later','slow')) and counts['successful']>=24
    practical = family(('hold','open','v02'))
    guard = bool(np.mean(store['simple_net'])<=1.05*np.mean(store['simple_hold']))
    return dict(primary=main,practical=main and practical and guard,guard=guard,
                tests=tests,counts=counts,averages={k:float(np.mean(x)) for k,x in store.items() if k not in counts})


def memory(root):
    grouped = defaultdict(list)
    modes = ('return_stable','return_switch','noise_stable','noise_switch')
    controls = ('w4','w12','w32','rule','shift')
    main = ('keep_32_vs_4','keep_32_vs_12','keep_net_vs_4','keep_net_vs_12','resume','specificity','sequence')
    practical = ['all_vs_'+k for k in controls]+['switch_vs_w32']
    coverage = defaultdict(lambda:np.zeros(2,dtype=int))
    for seed in range(1201301,1201314):
        d = read(root / f'line_{seed}.npz')
        paid = d['buy']
        assert paid.shape==(2,96,224) and np.all(paid.reshape(2,6,16,224).sum(2)==8)
        phase = d['phase']
        step = np.arange(224)
        assert np.all(d['G']==d['F']+32)
        past = (step>=d['S'][...,None])&(step<d['F'][...,None])
        lag = step-d['G'][...,None]
        keep = (lag>=-32)&(lag<0)
        restart = (lag>=0)&(lag<48)
        assert keep.sum()==192*32 and restart.sum()==192*48
        low = paid&(d['confidence']<.75)
        for w,world in enumerate(('strong','weak','null')):
            row = defaultdict(float)
            useful = np.zeros((2,96),bool)
            different = useful.copy()
            for m,name in enumerate(modes):
                a,b = [np.where(past&(m>=2),d[x][:,2],d[x][:,w]) for x in ('A','B')]
                role = d['start'][...,None]^((past&(m<2))|((lag>=0)&bool(m%2)))
                action = d['action'][:,w,m].swapaxes(0,1)
                width = d['width'][:,w,m]
                assert np.all((width!=0)==paid) and np.all((action!=-1)==paid)
                if m%2:
                    prefix = lag<=0
                    assert np.array_equal(width[prefix],d['width'][:,w,m-1][prefix])
                    assert np.array_equal(action[:,prefix],d['action'][:,w,m-1].swapaxes(0,1)[:,prefix])
                predicted = np.where(action==role,a,b)
                good = np.where(low,predicted,d['L'])==phase
                coin = np.where(low,.5*(a==phase)+.5*(b==phase),d['L']==phase)
                row['coin_'+name] = good[0].mean()-coin.mean()
                row['A_'+name] = (action[0]==role)[paid].mean()
                def diff(i,j,zone):
                    return (good[i].astype(int)-good[j])[zone].mean()
                for j,ctrl in enumerate(controls,1):
                    row['all_vs_'+ctrl]+=diff(0,j,keep|restart)/4
                if m%2==0:
                    row['stable']+=diff(0,8,restart)/2
                    continue
                for j,n in ((6,4),(7,12)):
                    row['keep_32_vs_'+str(n)]+=diff(8,j,keep)/2
                    row['keep_net_vs_'+str(n)]+=diff(0,j,keep)/2
                row['keep_net_vs_32']+=diff(0,8,keep)/2
                row['resume']+=diff(0,8,restart)/2
                row['switch_vs_w32']+=diff(0,3,restart)/2
                # Rotate four slots in each group of eight payments at each step.
                perm = np.zeros_like(width)
                mask = paid.transpose(0,2,1)
                perm.transpose(0,2,1)[mask] = np.roll(width.transpose(0,2,1)[mask].reshape(-1,8),4,axis=1).ravel()
                def sequence(use):
                    first = keep&low&(use==32)&good[8]&~good[6]&~good[7]
                    later = restart&low&~good[8]&(((use==4)&good[6])|((use==12)&good[7]))
                    before = keep&low&(use==32)&(action[6]!=action[8])&(action[7]!=action[8])
                    after = restart&low&(((use==4)&(action[6]!=action[8]))|((use==12)&(action[7]!=action[8])))
                    row['conflict_'+('net' if use is width else 'shift')] += (before.any(-1)&after.any(-1)).mean()/2
                    return first.any(-1)&later.any(-1)
                real,control = sequence(width),sequence(perm)
                row['seq_net']+=real.mean()/2
                row['seq_shift']+=control.mean()/2
                useful |= real
                different |= real!=control
            row['specificity'] = row['resume']-row['stable']
            row['sequence'] = row['seq_net']-row['seq_shift']
            grouped[world].append(row)
            coverage[world]+=[tally(useful),tally(different)]
    tables = {name:{k:estimate([r[k] for r in rows]) for k in rows[0]} for name,rows in grouped.items()}
    z = tables['null']
    clean = bool(all(abs(z['coin_'+m]['mean'])<=.003 and .45<=z['A_'+m]['mean']<=.55 for m in modes))
    def family(w,names):
        passed = fits({k:tables[w][k] for k in names})
        return clean and passed and bool(min(coverage[w])>=30)
    success = family('strong',main)
    practical_ok = family('strong',practical)
    return dict(primary=success,practical=success and practical_ok,transfer=family('weak',main),null_ok=clean,
                coverage={k:v.tolist() for k,v in coverage.items()},estimates=tables)



def depth(root):
    prices = np.array([1.,.5,.1,.3])
    labels = ('decline','cheap','reopen','permuted','off','deep','short','cal')
    contrasts = {name:[] for name in labels}
    opportunities, correct, outcomes, decisions = [],[],[],[]
    mixed = 0
    for s in range(54001,54014):
        lock = read(root / f'lock{s}.npz')
        raw = read(root / f'line{s}.npz')['totals']
        assert lock['seed']==s and raw.shape==(2,64,3,5,3,4)
        np.testing.assert_array_equal(lock['source'],s*1000+np.array([200,210]))
        assert np.isfinite(raw).all() and (raw[:,:,:,2:,0,3]==128).all()
        agree(raw[...,2],raw[...,3]*.010*4*15/288)
        for c in (3,4):
            agree(raw[:,:,:,2,0],raw[:,:,:,c,0])
        a = lock['a']
        assert np.isin(a,[0,1]).all()
        assert not (a.astype(bool)&(lock['free']==lock['global_bias'])[...,None]).any()
        b = lock['buy']
        assert b.shape==(2,64,3,2,4,2) and b.dtype==bool
        np.testing.assert_array_equal(b,lock['predicted']>0)
        for c in (1,2):
            np.testing.assert_array_equal(b[:,:,0,1],b[:,:,c,1])
        np.testing.assert_array_equal(lock['simple'],lock['model_calibration_gain']>0)
        # Reprice only the resources used by the package. Same true outcomes at each price.
        g = []
        for p in prices:
            costs = raw[...,:3].sum(-1)
            costs[:,:,:,2:,0] -= (1-p)*raw[:,:,:,2:,0,1]
            loss = (costs[...,:1]+costs[...,1:]).mean(2)/np.array([256,4224])
            fallback = np.where(a,loss[:,:,1],loss[:,:,0])
            g.append(fallback[:,:,None]-loss[:,:,2:])
        gain = np.repeat(np.stack(g,axis=3)[:,:,:,None],2,axis=3)
        decisions.append(b)
        outcomes.append(gain)
        b = b[:,:,:2,:,:3]
        gain = gain[:,:,:2,:,:3]
        first = b[...,:1,:]
        paid = ~first&b
        assert not paid[...,0,:].any()
        result = np.where(first,gain[...,:1,:],np.where(paid,gain,0.))
        # Conditional randomisation between histories and channels only after refusal.
        freq = paid.sum((1,2),keepdims=True)
        eligible = (~first).sum((1,2),keepdims=True)
        mixed += tally((freq>0)&(freq<eligible))
        expected = np.where(first,0.,freq/eligible.clip(min=1))
        agree(expected.sum((1,2),keepdims=True),freq)
        deep = prices[:3,None]==.1
        short = (prices[:3,None]<1.) & np.array([True,False])
        effects = (result[...,0,:]-gain[...,0,:],result[...,2,:],
                   result[...,2,:]-result[...,0,:],(paid-expected)*gain,result,
                   result-deep*gain,result-short*gain,result-lock['simple'][:3]*gain)
        for tag,diff in zip(labels,effects,strict=True):
            contrasts[tag].append(float(diff.mean()))
        possible = (gain[...,0,:]<0)&(gain[...,2,:]>0)
        opportunities.append(tally(possible))
        correct.append(tally(possible&paid[...,2,:]))
    rows = {k:estimate(contrasts[k]) for k in labels[:4]}
    rows2 = {k:estimate(contrasts[k]) for k in labels[4:]}
    all_main, all_extra = fits(rows), fits(rows2)
    won = sum(2*n>m for n,m in zip(correct,opportunities))
    covered = min(opportunities)>=30
    primary = bool(all_main and covered and won>=10 and mixed>0)
    practical = bool(primary and all_extra and rows2['off']['mean']>=.0001)
    g = np.stack(outcomes)
    b = np.stack(decisions)
    started = b[...,0,:]
    ref = g[...,0,:]
    values = np.where(started[...,None,:],ref[...,None,:],np.where(b,g,0.))
    def record(index,i):
        gain = g[...,i,:][index]
        net = values[...,i,:][index]
        before = ref[index]
        first = started[index]
        quote = b[...,i,:][index]
        resume = quote&~first
        bought = first|resume
        possible = (before<0)&(gain>0)
        return dict(n=int(gain.size),net=estimate(net.reshape(13,-1).mean(1)),
                    first=tally(first),second=tally(resume),quote=tally(quote),good=tally(net>0),
                    bad=tally(net<0),missed=tally(~bought&(gain>0)),stay=tally(~bought&(gain<0)),
                    opportunities=tally(possible),successful=tally(possible&resume),
                    expensive_bad=tally(before<0),wise_stop=tally((before<0)&~first))
    slices = {'short':np.s_[:,:,:,:2,:,0], 'long':np.s_[:,:,:,:2,:,1],
              'present':np.s_[:,:,:,:2,0,:], 'absent':np.s_[:,:,:,:2,1,:],
              'partial':np.s_[:,:,:,2,:,:]}
    full = np.s_[:,:,:,:2,:,:]
    by_price = {str(p):record(full,i) for i,p in enumerate(prices)}
    breakdown = {tag:{str(p):record(ix,i) for i,p in enumerate(prices)} for tag,ix in slices.items()}
    agree(by_price['0.1']['net']['mean'],rows['cheap']['mean'])
    agree(sum(by_price[str(p)]['net']['mean'] for p in prices[:3])/3,rows2['off']['mean'])
    assert by_price['0.1']['successful']==sum(correct)
    assert by_price['0.1']['opportunities']==sum(opportunities)
    return dict(primary=primary,practical=practical,families={'primary':rows,'practical':rows2},
                covered=covered,won=won,mixed=mixed,by_price=by_price,breakdown=breakdown,
                opportunities=opportunities,correct=correct)



def routing(root):
    # Rebuild all six choices and errors before restricting to paired queries.
    data = defaultdict(list)
    kinds = ('single','pair','absent','noise')
    names = ('T','F','K','H','N','V')
    price = np.array([.001,0.])
    offsets = [100,201,202,203,204,301,302,303,304]
    totals = np.zeros((4,6))
    counts = np.zeros(4)
    for s in (56100001,57100001,58100001):
        for start in range(0,48,8):
            z = read(root / f'{s}_{start:02d}.npz')
            agree(z['seeds'],s+1000*np.arange(start,start+8)[:,None]+offsets)
            pair = z['kind']==1
            assert pair.shape==(8,4,72) and np.all(pair.sum(-1)==24)
            v,c = z['base'],z['candidate']
            index = np.indices(v.shape)
            cost = z['cost'].astype(float)
            dc = cost[(*index,c)]-cost[(*index,v)]
            fee = dc[...,None]*.003/1.e6+price
            p,q,d,b = np.moveaxis(z['forecast'],-1,0)
            controls = [z['score']>.5,z['full_score']>.5,fee< -1.e-10,
                        np.broadcast_to(z['allowed'][...,None],fee.shape),
                        (p*((1-q)*b-q*d))[...,None]-fee>.00025,
                        np.zeros_like(fee,dtype=bool)]
            for j,chosen in enumerate(controls):
                act = np.where(chosen,c[...,None],v[...,None])
                agree(z['decision'][...,j,:],act)
                selected = np.take_along_axis(z['mse'],act,axis=-1)
                for k in range(4):
                    subset = selected[z['kind']==k]
                    totals[k,j] += subset.sum()
                    if not j:
                        counts[k] += subset.size
            for key in ('decision','mse','cost','base','candidate','width','wide','narrow','single','second'):
                data[key].append(z[key][pair])
    a = {key:np.concatenate(rows) for key,rows in data.items()}
    v,c = a['base'],a['candidate']
    i = np.arange(len(v))
    m,cost = a['mse'],a['cost'].astype(float)
    dec = a['decision']
    picked = dec!=v[:,None,None]
    chosen = picked[:,0]
    diff = m[i,c]-m[i,v]
    dc = cost[i,c]-cost[i,v]
    g = -diff-.003*dc/1.e6
    offered = c!=v
    groups = dict(stop=offered&(g-.001< -1.e-10),resume=offered&(g-.001< -1.e-10)&(g>1.e-10),
                  hold=offered&(g< -1.e-10))
    def successes(actions):
        first,second = actions.T
        return dict(stop=~first,resume=~first&second,hold=~first&~second)
    def cases(actions,eligible):
        ok = successes(actions)
        return {k:dict(n=tally(mask&eligible),success=tally(mask&eligible&ok[k]),
                       second=tally(mask&eligible&actions[:,1])) for k,mask in groups.items()}
    overhead = np.array([16522,16522,15259,15259,16090,14662])
    ind = i[:,None,None]
    loss = m[ind,dec]+.003*(cost[ind,dec]+overhead[:,None])/1.e6+picked*price
    policies = {}
    for j,key in enumerate(names):
        policies[key] = dict(loss=float(loss[:,j].mean()),
                             mse={k:float(totals[h,j]/counts[h]) for h,k in enumerate(kinds)},
                             overall=cases(picked[:,j],offered),
                             changed=cases(picked[:,j],abs(diff)>1.e-10))
    safety = {k:bool(totals[h,0]<=1.05*totals[h,5]) for h,k in enumerate(kinds)}
    coverage = {k:bool(tally(mask)>=100 and mask.reshape(3,-1).sum(1).min()>=20)
                for k,mask in groups.items()}

    # Exact expected loss under permutation within the allowed strata.
    strata = defaultdict(list)
    for n in np.flatnonzero(offered):
        strata[n//96,int(v[n]),int(c[n]),int(dc[n]),bool(chosen[n,0])].append(n)
    rho = np.zeros(len(v))
    for ids in strata.values():
        rho[ids] = chosen[ids,1].mean()
    agree(rho.sum(),chosen[:,1].sum())
    mixed = (rho>0)&(rho<1)
    effects = dict(groups=sum(int(mixed[ids[0]]) for ids in strata.values()),
                   members=tally(mixed),different=tally(mixed&chosen[:,1]),
                   effective=tally(mixed&chosen[:,1]&(abs(diff)>1.e-10)))
    draws = np.random.default_rng([56100001,1402]).integers(48,size=(20000,3,48))
    draws += np.arange(3)[None,:,None]*48
    def report(x,eligible=None):
        target = .5 if eligible is not None else 0.
        num = x.reshape(144,96).sum(-1).astype(float)
        den = np.full(144,96) if eligible is None else eligible.reshape(144,96).sum(-1)
        means = num.reshape(3,48).sum(1)/den.reshape(3,48).sum(1).clip(min=1)
        boot = num[draws].sum((1,2))/den[draws].sum((1,2)).clip(min=1)
        p = min(1.,2.*(1+min(tally(boot<=target),tally(boot>=target)))/20001.)
        low,high = np.percentile(boot,[2.5,97.5])
        return dict(mean=float(num.sum()/max(1,den.sum())),by_series=means.tolist(),
                    series_won=tally(means>target),low=float(low),high=float(high),target=target,p=p)
    tests = {k:report(mask&successes(chosen)[k],mask) for k,mask in groups.items()}
    tests.update({key:report((loss[:,j]-loss[:,0]).mean(-1)) for j,key in enumerate(names) if j})
    tests['permutation'] = report((rho-chosen[:,1])*diff/2)
    comparisons = ('V','K','H','N','permutation')
    for family in (groups,comparisons):
        holm({key:tests[key] for key in family})
    primary = all(coverage.values()) and all(tests[k]['passed'] for k in groups)
    practical = (primary and all(safety.values()) and all(tests[k]['passed'] for k in comparisons)
                 and effects['different']>=30 and effects['effective']>=10)

    def gain(alt):
        return m[i,v]-m[i,alt]+(cost[i,v]-cost[i,alt])*.003/1.e6
    multi = a['width']==2
    g1,g2 = gain(a['single']),gain(a['second'])
    first,second = a['narrow'][:,1]==v,a['wide'][:,1]
    add = multi&(g1< -1.e-10)&(g2>1.e-10)
    none = multi&(g1< -1.e-10)&(g2< -1.e-10)
    best = np.maximum(g1,g2)
    change = multi&(best-.001< -1.e-10)&(best>1.e-10)
    useful = (a['wide'][:,0]==v)&(gain(second)>1.e-10)
    extension = dict(total=tally(multi),new_useful=tally(add),reopened=tally(add&first&(second==a['second'])),
                     both_bad=tally(none),stayed=tally(none&first&(second==v)),
                     price_opportunities=tally(change),price_reopened=tally(change&useful),
                     incremental=float((gain(second)-gain(a['narrow'][:,1])-.003*960/1.e6)[multi].mean()))
    severe = [dict(n=tally(q),harm=float(diff[q].sum())) for q in [(diff>.1)&chosen[:,j] for j in (0,1)]]
    return dict(primary=primary,practical=practical,tests=tests,coverage=coverage,safety=safety,
                policies=policies,effects=effects,offered=tally(offered),high_ties=tally(offered&(abs(g-.001)<=1.e-10)),
                low_ties=tally(offered&(abs(g)<=1.e-10)),severe=severe,extension=extension)


def recalc(roots):
    return {name:fn(Path(folder)/'results') for name,fn,folder in zip(
            ('D-routing-14','D-temporal-14','B-depth-14','Life-H14'),
            (routing,memory,depth,life),roots,strict=True)}


if __name__=='__main__':
    if len(sys.argv)!=5 or not __debug__:
        raise SystemExit('python3 recheck.py ROUTING TEMPORAL DEPTH LIFE')
    print(json.dumps(recalc(sys.argv[1:]),indent=2,allow_nan=False))
