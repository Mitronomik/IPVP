"""Independent scoring of experimental records. No neural or training code required."""
from pathlib import Path
from collections import defaultdict
import json
import sys
import numpy as np


def t13(values):
    z = np.asarray(values, float)
    assert z.shape == (13,) and np.all(np.isfinite(z))
    m, d = z.mean(), 2.178813*z.std(ddof=1)/np.sqrt(13)
    return dict(mean=m, low=m-d, high=m+d)


def estimates(rows):
    assert len(rows) == 13 and all(r.keys() == rows[0].keys() for r in rows)
    return {k: t13([r[k] for r in rows]) for k in rows[0]}


def accepted(L, truth, tip, conf, paid):
    """Fixed threshold, and no free use of an unpurchased reading."""
    return np.where(paid & (conf < .75), tip, L) == truth


def recommendations(z,paid,coin):
    """Sum past purchased evidence in purchase order, strictly excluding the current step."""
    n,t = paid.shape
    idx = np.cumsum(paid,axis=1)-paid
    row = np.arange(n)[:,None]
    history = np.zeros((n,t+1),int)
    i,j = np.nonzero(paid)
    history[i,idx[i,j]+1] = z[i,j]
    cumulative = history.cumsum(1)
    back = np.maximum(0,idx[None]-np.array([4,12,32])[:,None,None])
    sums = cumulative[row,idx]-cumulative[row,back]
    return np.where(paid,np.where(sums==0,coin,sums<0),-1)


def inspect_reads(action,width,diverse,paid,role,A,B,truth,L,conf,coin):
    """Check all rule decisions and substitute the twelve-read advice on net's own trajectory."""
    use = action==role
    tips = np.where(use,A,B)
    hits = accepted(L,truth,tips,conf,paid).astype(float)
    obs = np.where(tips==truth,1,-3)*np.where((action==0)==(conf<.75),1,-1)
    shifted = np.zeros_like(width)
    t,r = np.nonzero(paid.T)
    donor = width[r,t].reshape(-1,32)[:,(np.arange(32)-8)%32]
    shifted[r,t] = donor.ravel()
    assert np.isin(width[paid],(4,12,32)).all() and (width[~paid]==0).all()
    for i,window in enumerate((width,4,12,32,shifted)):
        rec = recommendations(obs[i],paid,coin)
        if i==0:
            assert np.array_equal(diverse,rec.min(0)!=rec.max(0))
            same = accepted(L,truth,np.where(rec[1]==role,A,B),conf,paid).astype(float)
        chosen = np.where(window==4,rec[0],np.where(window==12,rec[1],rec[2]))
        np.testing.assert_array_equal(action[i],chosen)
    return hits,same


def temporal(root):
    worlds,modes = ('strong','weak','null'),('stable','single','triple')
    rows = defaultdict(list)
    for seed in range(901001,901014):
        with np.load(root/f'events_{seed}.npz', allow_pickle=False) as z:
            L, truth, A, B = [z[k] for k in ('L','phase','A','B')]
            paid, start, onset = z['buy'].astype(bool), z['start'], z['S']
            actions, conf, coin = z['action'], z['confidence'], z['coin']
            widths,div = z['width'],z['disagree']
            changes, mix = z['times'], z['strong_mask']
        assert np.all(changes[:,1] == onset) and (np.diff(changes,axis=1)>=28).all()
        assert np.all((changes>=[44,80,140]) & (changes<=[52,112,148]))
        assert paid.shape == (64, 192) and np.all((onset >= 80) & (onset <= 112))
        assert np.all(paid.reshape(4,16,192).sum(1) == 8)
        assert actions.shape == (3, 3, 6, 64, 192)
        assert ((actions >= 0) == paid).all() and (actions < 2).all() and (actions >= -1).all()
        for tip in (A,B):
            assert (tip[1]==np.where(mix,tip[0],tip[2])).all()
            assert not ((tip==L) & (L!=truth)).any()
            for group in (paid,~paid):
                assert np.all(((tip==truth)&group).reshape(3,4,16,192).sum(2)==6)
        for group in (paid,~paid):
            for hit in (False,True):
                for match in (False,True):
                    def total(tip):
                        event = group & ((tip==truth)==hit) & ((tip==L)==match)
                        return event.reshape(3,4,16,192).sum(2)
                    np.testing.assert_array_equal(total(A),total(B))
        shifts = np.arange(192)-changes[...,None]
        aligned = ((shifts>=0)&(shifts<12)).any(axis=1)
        for m,mode in enumerate(modes):
            role = np.broadcast_to(start[:,None],paid.shape).copy()
            windows = {'aligned':aligned}
            onset_mask = np.zeros_like(paid)
            for j in ([],[1],[0,1,2])[m]:
                dt = shifts[:,j]
                role ^= (dt>=0)
                for tag,a in [('before',-12),('early',0),('late',16)]:
                    windows[tag+str(j+1)] = (dt>=a)&(dt<a+12)
                onset_mask |= (dt>=0)&(dt<12)
            if m:
                same = shifts[:,2-m]<0
                for data in (widths,div,*[actions[:,:,i] for i in [0,1,2,3,5]]):
                    np.testing.assert_array_equal(data[:,0][:,same],data[:,m][:,same])
            for w,world in enumerate(worlds):
                action,width,diverse = actions[w,m],widths[w,m],div[w,m]
                hits,sub = inspect_reads(action,width,diverse,paid,role,A[w],B[w],truth,L,conf,coin)
                rew = hits.mean((1,2))-.15*paid.mean()
                exact = accepted(L,truth,np.stack((A[w],B[w])),conf,paid).mean()-.15*paid.mean()
                pick = action[0]==role
                r = dict(reward=rew[0],gain=rew[0]-exact,expected_coin=exact,rate_A=pick[paid].mean(),
                         width=width[paid].mean(),disagreement=diverse[paid].mean())
                for i,k in enumerate(['w4','w12','w32','shift','full'],1):
                    r['vs_'+k] = rew[0]-rew[i]
                for length in (4,12,32):
                    r['share'+str(length)] = (width[paid]==length).mean()
                    r['diff'+str(length)] = (width[diverse]==length).sum()/max(1,diverse.sum())
                for tag,group in windows.items():
                    r['A_'+tag] = pick[group&paid].mean()
                    r['width_'+tag] = width[group&paid].mean()
                for name,group in (('onset',onset_mask),('rest',~onset_mask)):
                    r['current_'+name] = ((hits[0]-sub)*group).mean()
                    r['history_'+name] = ((sub-hits[2])*group).mean()
                r['current'] = (hits[0]-sub).mean()
                r['history'] = (sub-hits[2]).mean()
                assert np.isclose(r['current']+r['history'],r['vs_w12'],rtol=0,atol=1e-14)
                rows[world,mode].append(r)
    cells,changes = {},{}
    for w in worlds:
        cells[w] = {}
        for m in modes:
            records = rows[w,m]
            passing = sum(r['vs_shift']>0 and sum(r['diff'+k]>=.1 for k in ('4','12','32'))>=2
                          for r in records)
            s = estimates(records)
            cells[w][m] = dict(estimates=s,passing=int(passing))
            if w=='null':
                cells[w][m]['warning'] = bool(abs(s['gain']['mean'])>.003 or abs(s['rate_A']['mean']-.5)>.05)
        changes[w] = t13([a['width_aligned']-b['width_aligned']
                          for a,b in zip(rows[w,'stable'],rows[w,'triple'])])
    clean = not any(z['warning'] for z in cells['null'].values())
    checks = {}
    for w in worlds[:2]:
        tri = cells[w]['triple']
        gate = {k:bool(tri['estimates'][k]['low']>0) for k in ['gain','vs_shift','vs_w4','vs_w12','vs_w32']}
        gate.update(passing=tri['passing']>=10,null_ok=clean,shortening=bool(changes[w]['low']>0),
                    stable_guard=bool(cells[w]['stable']['estimates']['vs_w32']['low']>-.002))
        checks[w] = gate
    return dict(cells=cells,shortening=changes,null_ok=clean,checks=checks,
                primary=all(checks['strong'].values()),transfer=all(checks['weak'].values()))


def components(pay,reference,delta):
    extra = pay & ~reference
    skipped = reference & ~pay
    assert np.all(delta[pay==reference]==0)
    return (extra*delta).mean(),(skipped*delta).mean()


def depth_all(root):
    import hashlib
    tariffs = np.array([.005,.030,.080])
    units = np.array([0,1,1,2])
    names = ('adaptive','global','split','joint','flat','rule','teacher','O','local','local_global')
    groups = ('low','mid','high','all')
    panels = ('held','base','new')
    rows,different = defaultdict(list),defaultdict(int)
    frozen = hashlib.sha256((root/'frozen.csv').read_bytes()).hexdigest()
    for seed in range(50001,50014):
        with np.load(root/f'cal{seed}.npz',allow_pickle=False) as c:
            bias = c['bias']
            grid = c['grid']
            assert bias.shape==(4,3) and np.array_equal(grid,np.array([0]+[v for i in range(1,51) for v in (i,-i)])/500)
            for i,source in enumerate(('source','local')):
                curve = c[source+'_curve']
                assert curve.shape==(101,3)
                assert np.array_equal(bias[2*i],grid[curve.argmax(0)])
                assert (bias[2*i+1]==grid[curve.mean(1).argmax()]).all()
        with np.load(root/f'line{seed}.npz',allow_pickle=False) as z:
            assert np.array_equal(bias,z['bias']) and z['frozen'].item()==frozen
            assert np.array_equal(z['tariffs'],tariffs)
            for panel in panels:
                n = 4096 if panel=='held' else 2048
                score,forced,plan,p,y = [z[panel+'_'+k] for k in ('score','forced','choices','p','y')]
                assert plan.shape==(n,3,13) and p.shape==(n,4) and np.isfinite(score).all()
                assert np.isin(plan,[0,1,2,3]).all() and np.isin(forced,[1,2,3]).all()
                for j,b in zip([0,1,8,9,2,10,11,12],[*bias,0.,*bias[0]]):
                    assert np.array_equal(plan[:,:,j],(score.astype(float)>b)*forced)
                assert (plan[:,:,7]==0).all()
                errors = (p.astype(float)-y[:,None])**2
                mse = np.take_along_axis(errors[:,None],plan,axis=2)
                quota = units[plan]
                paid = plan>0
                cost = quota*tariffs[None,:,None]
                management = (13+paid*15)*np.array([4,4,4,4,4,0,24,0,4,4,4,4,4])*.010/288
                net = .24-mse-cost-management
                parts = dict(mse=mse,cost=cost,management=management,quota=quota,
                             excess=np.maximum(0,quota-quota[:,:,6:7]),pay=paid.astype(float))
                for j,k in enumerate(groups):
                    s = slice(j,j+1) if j<3 else slice(None)
                    charge = net[:,s,:]
                    a = charge[:,:,0]
                    line = {'vs_'+name:(a-charge[:,:,i]).mean() for i,name in enumerate(names) if i}
                    line['vs_permuted'] = a.mean()-charge[:,:,10:].mean()
                    line['local_vs_global_local'] = (charge[:,:,8]-charge[:,:,9]).mean()
                    line['local_vs_split'] = (charge[:,:,8]-charge[:,:,2]).mean()
                    for i,key in ((1,'global'),(2,'split')):
                        for label,v in parts.items():
                            line[label+'_change_'+key] = (v[:,s,0]-v[:,s,i]).mean()
                        pay,other = paid[:,s,0],paid[:,s,i]
                        line['added_'+key] = (pay&~other).mean()
                        line['removed_'+key] = (~pay&other).mean()
                        plus,minus = components(pay,other,a-charge[:,:,i])
                        line['buy_contribution_'+key] = plus
                        line['skip_contribution_'+key] = minus
                        assert abs(plus+minus-line['vs_'+key])<1e-14
                    different[panel,k] += int(np.ptp(bias[0])>0 and (paid[:,s,0]!=paid[:,s,1]).any())
                    rows[panel,k].append(line)
    out = {panel:{k:dict(estimates=estimates(rows[panel,k]),different=different[panel,k],
                         wins=int(sum(line['vs_split']>0 for line in rows[panel,k])))
                  for k in groups} for panel in panels}
    def above(key,k='all',bound=0.,panel='held'):
        return bool(out[panel][k]['estimates']['vs_'+key]['low']>bound)
    high = out['held']['high']
    calibration = dict(high_gain=above('split','high'),wins=high['wins']>=10,
        mse_guard=bool(high['estimates']['mse_change_split']['high']<.002),
        overall_gain=above('split'),base_guard=above('split','all',-.002,'base'),
        low_guard=above('split','low',-.002),mid_guard=above('split','mid',-.002))
    tariff = dict(high_vs_global=above('global','high'),overall_vs_global=above('global'),
                  permuted=above('permuted'),different=out['held']['all']['different']>=10)
    rivals = {k+'_'+v:above(k,v) for k in ('joint','flat','rule') for v in ('all','high')}
    first = all(calibration.values())
    main = first and all(tariff.values())
    return dict(panels=out,calibration=first,primary=main,practical=main and all(rivals.values()),
                checks=dict(calibration=calibration,tariff=tariff,competitors=rivals))


def matching(strata, switch, delta):
    """Within each stratum, redistribute only switch flags, preserving their count."""
    cells = defaultdict(list)
    for i, key in enumerate(strata):
        cells[tuple(key)].append(i)
    movable = np.zeros(len(switch), bool)
    perm = np.empty(len(switch))
    optimum = np.empty(len(switch))
    for cell in cells.values():
        n = len(cell)
        m = int(switch[cell].sum())
        movable[cell] = (0 < m < n)
        perm[cell] = delta[cell].mean() * (m/n)
        optimum[cell] = np.sort(delta[cell])[::-1][:m].sum()/n
    return movable, perm, optimum


def routing(root):
    fields = ('kind','mse','cost','decision','candidate','p','q','d0','q0','b0','repeated')
    cols = defaultdict(list)
    for seed in (30100001,31100001,32100001):
        for part in (f'{j:02d}' for j in range(0,144,8)):
            with np.load(root/f'{seed}_{part}.npz', allow_pickle=False) as z:
                for k in fields:
                    cols[k].append(z[k])
    kind, mse, cost, all_actions, alt, p, q, d0, q0, b0, repeated = (np.concatenate(cols[k]) for k in fields)
    assert kind.shape == (432, 6, 72)
    for k,n in enumerate([24,24,12,12]):
        assert ((kind == k).sum(2) == n).all()
    assert ((all_actions>=0)&(all_actions<=2)).all()
    assert np.isfinite(mse).all() and (mse>=0).all()
    pairs = kind == 1
    assert np.all(pairs.sum((1,2)) == 144)
    actions = all_actions[..., 1, :]
    picked = np.take_along_axis(mse, actions, axis=-1)
    assert not (repeated & ~pairs).any()
    fresh = (~repeated[pairs]).reshape(432,144)
    decisions = actions[pairs]
    candidate,base = decisions[:,4],decisions[:,5]
    proposal = alt[...,1][pairs]
    assert np.all((candidate==proposal)|(candidate==base))
    for a in (p,q,q0,b0,d0):
        assert np.isfinite(a).all() and (a>=0).all() and (a<=1.).all()
    assert max(b0.max(),d0.max())<=.1+1e-14
    loss_x, loss_b = p*q*d0, p*q0*d0
    gain_x, gain_b = p*(1-q)*b0, p*(1-q0)*b0
    cost_d = (np.take_along_axis(cost,alt[...,1:2],axis=3)[...,0]
              -np.take_along_axis(cost,actions[...,5:6],axis=3)[...,0])*.003/1e6
    vetoes = {0:loss_x+cost_d>gain_x, 1:loss_x+cost_d>gain_b, 2:loss_b+cost_d>gain_b,
              3:np.minimum(1,2*p)*q*d0>.002, 10:loss_x>.002}
    for i, refuse in vetoes.items():
        np.testing.assert_array_equal(actions[...,i], np.where(refuse,actions[...,5],actions[...,4]))
    e, c = mse[pairs], cost[pairs]
    ix = np.arange(len(base))
    overhead = np.array([15364,15364,15265,15361,15259,14662,15062,0,12288,12288,15360])
    chosen = picked[pairs]
    bill = (np.take_along_axis(c, decisions, axis=1) + overhead)*.003/1e6
    loss = chosen + bill
    advantage = chosen[:,5]-chosen[:,4]
    delta_cost = c[ix,candidate]-c[ix,base]
    rng = np.random.default_rng([30100001,1002])
    draws = rng.integers(144,size=(20000,3,144)) + np.arange(3)[None,:,None]*144

    def clustered(x):
        by_life = x.reshape(432,-1).mean(1)
        means = by_life.reshape(3,144).mean(1)
        dist = np.concatenate([by_life[chunk].mean((1,2)) for chunk in np.array_split(draws,10)])
        low,high = np.percentile(dist,[2.5,97.5])
        return dict(mean=by_life.mean(),low=low,high=high,series=means.tolist(),wins=int((means>0).sum()))

    def wins(s):
        return bool(s['low']>0 and s['wins']>=2)

    names = ('X','F','B','Q','H','V','U','R','J','S','K')
    methods,local,sufficient,timing,practical = {},{},{},{},{}
    for key,i in [('Q',3),('K',10)]:
        policy = decisions[:,i]
        assert np.all((policy==candidate)|(policy==base))
        veto,switch = policy!=candidate,policy!=base
        assert np.array_equal(veto.astype(int)+switch,(candidate!=base).astype(int))
        raw = chosen[:,5]-chosen[:,i]
        groups = zip(ix//144,base,candidate,delta_cost)
        moved,matched,optimum = matching(groups,switch,advantage)
        gains = {other:clustered(loss[:,j]-loss[:,i]) for j,other in enumerate(names) if j!=i}
        diff = chosen[:,4]-chosen[:,i]
        gains.update(permutation=clustered(raw-matched),oracle_margin=clustered(optimum-raw),
                     harm_reduction=clustered(diff.clip(min=0)),missed_benefit=clustered((-diff).clip(min=0)),
                     fee_saved_vs_H=clustered(bill[:,4]-bill[:,i]))
        assert abs(gains['H']['mean']-gains['harm_reduction']['mean']+
                   gains['missed_benefit']['mean']-gains['fee_saved_vs_H']['mean'])<1e-14
        by_life = (loss[:,4]-loss[:,i]).reshape(432,144).mean(1)
        top = int(abs(by_life).argmax())
        reduced = np.delete(by_life,top).mean()
        counts = dict(vetoed=int(veto.sum()),vetoed_effective=int((abs(diff)>1e-10).sum()),
                      H_switched=int((candidate!=base).sum()),switched=int(switch.sum()),
                      movable=int((moved&switch).sum()),moved_effective=int((moved&(abs(raw)>1e-10)).sum()))
        local[key+'_H'] = wins(gains['H']) and counts['vetoed']>=30 and counts['vetoed_effective']>=10
        sufficient[key] = counts['movable']>=30 and counts['moved_effective']>=10
        timing[key] = sufficient[key] and wins(gains['permutation'])
        guard = [bool(picked[...,i][kind==k].mean()<=1.05*picked[...,7][kind==k].mean()) for k in range(4)]
        practical[key] = all(guard) and all(wins(gains[t]) for t in ('R','J','S','U','V'))
        methods[key] = dict(gains=gains,effects=counts,mse_guard=guard,excluded_zero_based=top,
                            gain_without_largest=reduced)
    different = int((decisions[:,3]!=decisions[:,10]).sum())
    effective = int((abs(chosen[:,3]-chosen[:,10])>1e-10).sum())
    local['Q_K'] = wins(methods['Q']['gains']['K']) and different>=30 and effective>=10
    confirmed = {}
    for key in ('Q_H','K_H','Q_K'):
        confirmed[key] = local[key] and all(confirmed.values())
    full = {k:confirmed[k+'_H'] and timing[k] and practical[k] for k in ('Q','K')}
    new = {}
    for label,i,j in [('Q_H',3,4),('K_H',10,4),('Q_K',3,10)]:
        assert np.all(fresh.sum(1)>0)
        x = (loss[:,j]-loss[:,i]).reshape(fresh.shape)
        new[label] = clustered((x*fresh).sum(1)/fresh.sum(1))
    return dict(observations=int(kind.size),pairs=int(pairs.sum()),fresh_pairs=int(fresh.sum()),
                primary=confirmed['Q_H'],doubling=confirmed['Q_K'],passed=full['Q'],full=full,
                different=different,effective=effective,local=local,confirmed=confirmed,timing=timing,
                practical=practical,sufficient=sufficient,methods=methods,fresh=new,
                fresh_positive={k:bool(v['low']>0) for k,v in new.items()},
                net={key:loss[:,j].mean() for j,key in enumerate(names)})


def recalc(roots):
    r, t, b = [Path(p)/'results' for p in roots]
    return {'D-routing-10': routing(r), 'D-temporal-10': temporal(t),
            'B-depth-10': depth_all(b)}


if __name__ == '__main__':
    if len(sys.argv) != 4 or not __debug__:
        raise SystemExit('python3 recheck.py ROUTING TEMPORAL DEPTH')
    print(json.dumps(recalc(sys.argv[1:]), indent=2, allow_nan=False))
