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
    d90 = 1.782288*z.std(ddof=1)/np.sqrt(13)
    return dict(mean=m, low=m-d, high=m+d, low90=m-d90, high90=m+d90)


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


def substitute(rec, width):
    return np.where(width==4,rec[0],np.where(width==12,rec[1],rec[2]))


def within_one(x):
    return bool(-1<x['low90'] and x['high90']<1)


def block(root, seed):
    with np.load(root/f'events_{seed}.npz',allow_pickle=False) as z:
        a,b,addr = z['A'],z['B'],z['start']
        l,truth,conf = z['L'],z['phase'],z['confidence']
        paid,coin,s = z['buy'].astype(bool),z['coin'],z['S']
        action,width = z['action'],z['width']
    assert action.shape==(3,2,6,64,192) and width.shape==(3,2,64,192)
    assert np.all((80<=s)&(s<=112))
    assert np.all(paid.reshape(4,16,192).sum(1)==8)
    for tip in (a,b):
        for choices in (paid,~paid):
            assert (((tip==truth)&choices).reshape(3,4,16,192).sum(2)==6).all()
    assert ((action>=0)==paid).all() and (action<2).all() and (action>=-1).all()
    assert np.isin(width[:,:,paid],(4,12,32)).all() and (width[:,:,~paid]==0).all()
    dt = np.arange(192)-s[:,None]
    masks = {k:(dt>=t)&(dt<t+12) for k,t in zip(
        ['before','early','delay','middle','later','late'],[-12,0,16,32,48,64])}
    masks.update(post=(dt>=0)&(dt<76),all=np.ones_like(paid))
    assert all(2*(paid&mask).sum()==mask.sum() for mask in masks.values())
    out = {}
    for i,world in enumerate(('strong','weak','null')):
        w,act = width[i],action[i]
        assert np.array_equal(w[0][dt<=0],w[1][dt<=0])
        assert np.array_equal(act[0][:,dt<=0],act[1][:,dt<=0])
        assert np.array_equal(act[0,0],act[0,4]) and np.array_equal(act[0,0],act[0,5])
        coin_hit = accepted(l,truth,np.stack([a[i],b[i]]),conf,paid).mean()
        r = dict(expected_coin=coin_hit-.15*paid.mean())
        picks,hits = [],[]
        for m,mode in enumerate(('stable','single')):
            role = addr[:,None]^(dt>=0) if m else addr[:,None]
            chosen = act[m]==role
            tips = np.where(chosen,a[i],b[i])
            h = accepted(l,truth,tips,conf,paid).astype(float)
            z = np.where(tips==truth,1,-3)*np.where((act[m]==0)==(conf<.75),1,-1)
            for k,window in enumerate((w[m],4,12,32,w[0])):
                rec = recommendations(z[k],paid,coin)
                np.testing.assert_array_equal(act[m,k],substitute(rec,window))
                if k==0:
                    np.testing.assert_array_equal(act[m,5],substitute(rec,w[0]))
            r['gain_'+mode] = h[0].mean()-coin_hit
            r['A_'+mode] = chosen[0,paid].mean()
            picks.append(chosen[0])
            hits.append(h)
        for tag,mask in masks.items():
            uses = paid&mask
            for m,mode in enumerate(('stable','single')):
                r['width_'+mode+'_'+tag] = w[m,uses].mean()
                r['A_'+mode+'_'+tag] = picks[m][uses].mean()
                r['accuracy_'+mode+'_'+tag] = hits[m][0,mask].mean()
            r['D_'+tag] = (w[0,uses].astype(int)-w[1,uses]).mean()
            for k,name in enumerate(('net','w4','w12','w32','paired','one')):
                r['vs_'+name+'_'+tag] = (hits[1][0,mask]-hits[1][k,mask]).mean()
            if tag in ('delay','post'):
                immediate = hits[1][0,mask]-hits[1][5,mask]
                past = hits[1][5,mask]-hits[1][4,mask]
                r['history_'+tag] = past.mean()
                r['better_'+tag] = int((immediate>0).sum())
                r['worse_'+tag] = int((immediate<0).sum())
                assert abs(r['vs_paired_'+tag]-immediate.mean()-past.mean())<1e-14
        r['rise'] = r['D_delay']-r['D_early']
        r['fall'] = r['D_delay']-r['D_late']
        out[world] = r
    return out


def temporal(root):
    pairs = [(block(root,k),block(root,k+20000)) for k in range(911101,911114)]
    worlds = {}
    for world in ('strong','weak','null'):
        records = [{k:(a[world][k]+b[world][k])/2 for k in a[world]} for a,b in pairs]
        sensitivity = [{k:t13([both[i][world][k] for both in pairs])
                        for k in ('D_delay','rise','fall','D_late','vs_paired_delay','vs_one_delay','vs_paired_post')}
                       for i in range(2)]
        counts = {k:int(2*sum(v[k] for v in records)) for k in records[0] if k.startswith(('better_','worse_'))}
        worlds[world] = dict(estimates=estimates(records),blocks=sensitivity,counts=counts,
                             passing=int(sum(v['D_delay']>0 for v in records)))
    n = worlds['null']['estimates']
    clean = within_one(n['D_delay']) and all(abs(n['gain_'+x]['mean'])<=.003 and
            abs(n['A_'+x]['mean']-.5)<=.05 for x in ('single','stable'))
    for world in ('strong','weak'):
        cell = worlds[world]
        e = cell['estimates']
        def positive(*keys):
            return all(e[k]['low']>0 for k in keys)
        delay = positive('D_delay','rise') and cell['passing']>=10
        recovery = positive('fall') and within_one(e['D_late'])
        main = clean and delay and recovery
        quality = positive('vs_paired_delay','vs_one_delay','vs_paired_post')
        fixed = clean and positive('vs_w4_all','vs_w12_all','vs_w32_all')
        cell['checks'] = dict(delay=delay,recovery=recovery,primary=main,quality=quality,
                              benefit=main and quality,practical=fixed)
    a = worlds['strong']['checks']
    return dict(worlds=worlds,null_ok=clean,primary=a['primary'],benefit=a['benefit'],
                practical=a['practical'],transfer=worlds['weak']['checks']['primary'])


def split_gain(call, gain):
    """Fixed-horizon randomization across environments, then within each one."""
    same_horizon = call[:2].mean((0,1))
    same_world = call.mean(1,keepdims=True)
    return (same_world-same_horizon)*gain, (call-same_world)*gain


def depth_all(root):
    rows = defaultdict(list)
    both = 0
    drift,length = [],[]
    totals = np.array([256.,4224.])
    grid = np.array([0]+[v for i in range(1,51) for v in (i,-i)])/500
    for seed in range(51001,51014):
        with np.load(root/f'line{seed}.npz',allow_pickle=False) as archive:
            z = dict(archive)
        x,score = z['x'],z['score']
        assert score.shape==(3,48,2) and x.shape==(3,48,14) and np.isfinite(score).all()
        with np.load(root/f'train{seed}.npz',allow_pickle=False) as f:
            assert f['x'].shape==(2,96,14) and np.array_equal(f['global_bias'],z['global_bias'])
            assert not np.intersect1d(f['fingerprint'],z['fingerprint']).size
            h = np.tanh(((x-f['x_mean'])/f['x_std'])@f['0.weight'].T+f['0.bias'])
            alt = (h@f['2.weight'].T+f['2.bias'])*f['y_std']+f['y_mean']
            np.testing.assert_array_equal(alt>0,score>0)
        with np.load(root/f'probes{seed}.npz',allow_pickle=False) as f:
            s,v = f['score'].astype(float),f['delta']
        assert s.shape==v.shape==(3,48,128)
        costed = ((s<=z['global_bias'])*v).sum(-1)
        np.testing.assert_allclose(costed,z['probe'],rtol=0,atol=1.e-11)
        reward = np.stack([((s>threshold)*v).sum(-1) for threshold in grid])
        np.testing.assert_array_equal(z['bias'],grid[reward.argmax(0)])
        for k in ('probe','future'):
            expected = z[k+'_error_saved']-z[k+'_cost']-z[k+'_control']
            np.testing.assert_allclose(z[k],expected,atol=1e-10,rtol=0)
        call = score>0
        simple = np.zeros_like(call)
        simple[:,:,1] = abs(x[:,:,2]-x[:,:,9])>=.1
        np.testing.assert_array_equal(simple,z['simple'])
        def combine(key):
            return (z['probe'+key][...,None]+z['future'+key])/totals
        gain = combine('')
        net = call*gain
        between,within = split_gain(call,gain)
        perm = (call.astype(float)-call[:2].mean((0,1)))*gain
        assert np.allclose(between+within,perm,rtol=0,atol=1e-14)
        values = dict(request=call,vs_global=net,vs_simple=net-gain*simple,vs_always=net-gain,
                      vs_flip=net-call[...,::-1]*gain,vs_permuted=perm,
                      between=between,within=within,always=gain,oracle=gain.clip(min=0),
                      probe=call*z['probe'][...,None]/totals,future=call*z['future']/totals,
                      added_cost=call*combine('_cost'),control=call*combine('_control'),
                      error_saved=call*combine('_error_saved'))
        assert np.allclose(net,values['probe']+values['future'],rtol=0,atol=1e-13)
        both += int(net[:2].mean()>0 and perm[:2].mean()>0)
        freq = call.mean(1)
        drift.append(freq[1,1]-freq[0,1])
        length.append(freq[1,1]-freq[1,0])
        for name,ids in [('main',[0,1]),('base',[0]),('held',[1]),('mix',[2])]:
            for horizon,idx in [('all',[0,1]),('short',[0]),('long',[1])]:
                rows[name,horizon].append({k:v[ids][:,:,idx].mean() for k,v in values.items()})
    panels = {k:{h:estimates(rows[k,h]) for h in ('all','short','long')} for k in ('main','base','held','mix')}
    base = panels['main']['all']
    d,l = t13(drift),t13(length)
    checks = dict(detection=bool(d['low']>0 and panels['held']['long']['vs_global']['low']>0),
                  profit=both>=10 and all(base[k]['low']>0 for k in ('vs_global','vs_always','vs_permuted')),
                  duration=bool(l['low']>0 and base['vs_flip']['low']>0),
                  practical=bool(base['vs_simple']['low']>0 and panels['base']['all']['vs_global']['low']>-.0005
                                 and panels['held']['short']['vs_global']['low']>-.0005))
    return dict(panels=panels,drift=d,length=l,checks=checks,both=both,practical=all(checks.values()),
                primary=all(checks[k] for k in ('detection','profit','duration')))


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


def shapley(loss):
    """Reduction of loss on adding each of P, Q, M in all possible orders."""
    from itertools import permutations
    # Bit 0 enables P, bit 1 enables Q, bit 2 enables M.
    columns = [7,4,5,3,6,2,1,0]
    out = np.zeros(loss.shape[:-1]+(3,))
    for order in permutations(range(3)):
        before = 0
        for bit in order:
            new = before | (1 << bit)
            out[...,bit] += (loss[...,columns[before]]-loss[...,columns[new]])/6
            before = new
    np.testing.assert_allclose(out.sum(-1),loss[...,7]-loss[...,0],rtol=0,atol=1.e-13)
    return out


def routing(root):
    fields = ('kind','mse','cost','decision','repeated','p','q','d','b','p0','q0','d0','b0')
    cols = defaultdict(list)
    for seed in (40100001,41100001,42100001):
        for start in range(0,112,8):
            with np.load(root/f'{seed}_{start:02d}.npz',allow_pickle=False) as z:
                for k in fields:
                    cols[k].append(z[k])
    kind, mse, cost, plans, seen, *model = (np.concatenate(cols[k]) for k in fields)
    assert kind.shape==(336,4,72) and plans.shape==kind.shape+(16,)
    for i,n in enumerate((24,24,12,12)):
        assert ((kind==i).sum(-1)==n).all()
    assert np.isin(plans,[0,1,2]).all() and np.isfinite(mse).all()
    pair = kind==1
    assert (pair.sum((1,2))==96).all() and not (seen&~pair).any()
    fresh = (~seen[pair]).reshape(336,96)
    assert fresh.any(1).all()
    err = np.take_along_axis(mse,plans,axis=-1)
    decisions = plans[pair]
    y = err[pair]
    price = np.take_along_axis(cost[pair],decisions,axis=-1)
    overhead = np.array([15562]*8+[15259,14662,15062,0,12288,12288,15361,15360])
    loss = y+(price+overhead)*.003/1e6
    proposed,base = decisions[:,8],decisions[:,9]
    allowed = proposed!=base
    dc = price[:,8]-price[:,9]
    p,q,d,b,p0,q0,d0,b0 = [x[pair] for x in model]
    for v in (p,q,p0,q0,d,b,d0,b0):
        assert np.isfinite(v).all() and ((0<=v)&(v<=1)).all() and (v[~allowed]==0).all()
    assert max(np.max(x) for x in (d,b,d0,b0))<=.1+1e-14
    def accept(prob,bad,harm,benefit):
        return prob*((1-bad)*benefit-bad*harm)-dc*.003/1e6>.00025
    for i,bits in enumerate((7,6,5,3,1,2,4,0)):
        keep = accept(p if bits&1 else p0, q if bits&2 else q0,d if bits&4 else d0,b if bits&4 else b0)
        np.testing.assert_array_equal(decisions[:,i],np.where(keep,proposed,base))
    for j,factor in [(14,np.minimum(1,2*p)),(15,p)]:
        np.testing.assert_array_equal(decisions[:,j],np.where(factor*q*d0>.002,base,proposed))
    diff = y[:,8]-y[:,9]
    affected = allowed&(abs(diff)>1.e-10)
    bad = diff>1.e-10
    size = abs(diff).clip(max=.1)
    outcomes = dict(better=int((diff< -1.e-10).sum()),worse=int(bad.sum()),tied=int((allowed&~affected).sum()))
    assert sum(outcomes.values())==allowed.sum()
    support = min(outcomes.values())>=50
    rng = np.random.default_rng([40100001,1102])
    draws = rng.integers(112,size=(20000,3,112))+np.arange(3)[None,:,None]*112

    def clustered(x):
        life = x.reshape(336,-1).mean(1)
        means = life.reshape(3,112).mean(1)
        dist = np.concatenate([life[z].mean((1,2)) for z in np.array_split(draws,8)])
        lo,hi,c,d = np.percentile(dist,[2.5,97.5,2.5/3,100.-2.5/3])
        return dict(mean=life.mean(),low=lo,high=hi,corrected=[c,d],series=means.tolist(),wins=int((means>0).sum()))

    def passes(record,adjust=False):
        bound = record['corrected'][0] if adjust else record['low']
        return bool(bound>0 and record['wins']>=2)

    forecasts,scores,choice,transfer = {},{},{},{}
    for k,target,pred,control,mask in (
            ('P',affected,p,p0,allowed),('Q',bad,q,q0,affected),
            ('M',size,np.where(bad,d,b),np.where(bad,d0,b0),affected)):
        x,x0 = (pred-target)**2,(control-target)**2
        stat = clustered(np.where(mask,x0-x,0))
        scores[k] = dict(n=int(mask.sum()),gain=stat,error=x[mask].mean() if mask.any() else None,
                         baseline_error=x0[mask].mean() if mask.any() else None)
        forecasts[k] = support and passes(stat,True)
    names = ('A','noP','noQ','noM','P','Q','M','static','H','V','U','R','J','S','Q10','K10')
    gains,effects,new_pairs = {},{},{}
    for j,k in enumerate(names[1:],1):
        gap = loss[:,j]-loss[:,0]
        gains[k] = clustered(gap)
        new_pairs[k] = clustered((gap.reshape(336,96)*fresh).sum(1)/fresh.sum(1))
        effects[k] = dict(different=int((decisions[:,j]!=decisions[:,0]).sum()),
                          effective=int((abs(y[:,j]-y[:,0])>1.e-10).sum()))
    for k in ('P','Q','M'):
        counts = effects['no'+k]
        choice[k] = counts['different']>=30 and counts['effective']>=10 and passes(gains['no'+k],True)
        transfer[k] = forecasts[k] and choice[k]
    switch = decisions[:,0]!=base
    criteria = zip(np.arange(len(base))//96,base,proposed,dc)
    moved,matched,_ = matching(criteria,switch,-diff)
    gains['permutation'] = clustered(y[:,9]-y[:,0]-matched)
    movable,effective = int((moved&switch).sum()),int((moved&switch&affected).sum())
    effects['permutation'] = dict(movable=movable,moved_effective=effective)
    checks = {k:passes(gains[k]) for k in (*names[8:],'static','permutation')}
    checks['sufficient'] = movable>=30 and effective>=10
    for i,key in enumerate(('single','pair','absent','noise')):
        checks['mse_'+key] = bool(err[...,0][kind==i].mean()<=1.05*err[...,11][kind==i].mean())
    contrib = shapley(loss[:,:8])
    contributions = {k:clustered(contrib[:,i]) for i,k in enumerate('PQM')}
    return dict(observations=int(kind.size),pairs=int(pair.sum()),fresh_pairs=int(fresh.sum()),
                primary=all(forecasts.values()),practical=all(checks.values()),
                passed=all(transfer.values()) and all(checks.values()),support=support,forecast=forecasts,
                choice=choice,transfer=transfer,checks=checks,outcomes=outcomes,scores=scores,
                gains=gains,effects=effects,fresh=new_pairs,shapley=contributions,
                net={k:loss[:,j].mean() for j,k in enumerate(names)})


def recalc(roots):
    r, t, b = [Path(p)/'results' for p in roots]
    return {'D-routing-11': routing(r), 'D-temporal-11': temporal(t),
            'B-depth-11': depth_all(b)}


if __name__ == '__main__':
    if len(sys.argv) != 4 or not __debug__:
        raise SystemExit('python3 recheck.py ROUTING TEMPORAL DEPTH')
    print(json.dumps(recalc(sys.argv[1:]), indent=2, allow_nan=False))
