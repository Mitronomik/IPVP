"""Reconstruct the archived decisions without importing the study runner."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import stdtr
import torch
from torch.nn.functional import linear

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT/'D-temporal-11-20261229'
if not PREV.exists():
    PREV = ROOT/'time11'
sys.path.insert(0,str(PREV))
import audit11 as prev

eq = np.testing.assert_array_equal
close = prev.close
W = ('strong','weak','null')
M = ('stable','stay','return','noise')
P = ('net','w4','w12','w32','rule','shift','paired','one')


def check_generation(x,seed):
    r = np.random.default_rng([seed,302])
    start = r.permutation([0,1]*3)
    eq(x['start'],np.repeat(start,16))
    eq(x['S'],np.repeat(r.integers(80,113,6),16))
    eq(x['coin'],r.integers(2,size=(96,224),dtype=np.int8))
    dur = np.random.default_rng([seed,1201])
    for i in [0,1]:
        eq(x['d'][x['start']==i],np.repeat(dur.permutation([4,12,24]),16))
    eq(x['F'],x['S']+x['d'])
    eq(x['times'][:,1],x['S'])
    sel = np.random.default_rng([seed,305]).random((6,224))<.5
    eq(x['strong_mask'],np.repeat(sel,16,axis=0))
    paid = x['buy']
    draws = np.random.default_rng([seed,301]).random((6,16,224))
    eq(paid.reshape(6,16,224),draws<=np.sort(draws,axis=1)[:,7:8])
    for name in ('A','B'):
        z = x[name]
        eq(z[1],np.where(x['strong_mask'],z[0],z[2]))
        assert not ((z==x['L']) & (x['L']!=x['phase'])).any()
        assert np.isin(z,[0,1,2,3]).all()
    def grouped(z):
        return z.reshape(6,16,224).sum(axis=1)
    for mask in paid,~paid:
        assert np.all(grouped(mask)==8)
        for w in range(3):
            assert np.all(grouped(mask&(x['A'][w]==x['phase']))==6)
            assert np.all(grouped(mask&(x['B'][w]==x['phase']))==6)
            for same in True,False:
                stratum = mask & ((x['L']==x['phase'])==same)
                quota = grouped(stratum & (x['A'][0]!=x['phase']))
                for name in 'AB':
                    eq(quota,grouped(stratum & (x[name][w]!=x['phase'])))
                    prefer = stratum & ((x['confidence']<.75)==(name=='B'))
                    eq(grouped(prefer & (x[name][0]!=x['phase'])), np.minimum(grouped(prefer),quota))
    assert np.all(x['action'][...,~paid]==-1) and np.isin(x['action'][...,paid],[0,1]).all()
    assert np.all(x['width'][...,~paid]==0) and np.isin(x['width'][...,paid],[4,12,32]).all()
    same = np.arange(224)<=x['S'][:,None]
    for v in x['width'],x['action'][:,:,0]:
        eq(v[:,0][:,same],v[:,1][:,same])


def lengths(inputs,labels,state):
    # Repack the offline prefix sums as a chronological batch. At each step
    # compare the original float32 selector's decision, preserving batch width.
    batch = torch.tensor(np.stack(inputs,axis=1).reshape(224,576,14),dtype=torch.float32)
    expected = np.stack(labels,axis=1).reshape(224,576)
    for i,features in enumerate(batch):
        x = torch.cat((features,-features))
        for layer in ('0','2','4'):
            x = linear(x,torch.from_numpy(state[layer+'.weight']),torch.from_numpy(state[layer+'.bias']))
            if layer!='4':
                x = torch.tanh(x)
        scores = x.numpy().reshape(2,576,3).mean(0)
        eq(np.array([4,12,32])[scores.argmax(1)],expected[i])


def check_choices(x,state,rows):
    buy = x['buy']
    i,t = np.where(buy)
    ids = np.argsort(t,kind='stable')
    low = x['confidence']<.75
    after = np.arange(224)>=x['S'][:,None]
    branch = np.arange(224)>=x['F'][:,None]
    during = after & ~branch
    period = branch & (np.arange(224)<x['F'][:,None]+76)
    s17 = np.isin(np.arange(224)-x['S'][:,None],np.arange(16,28))
    f17 = np.isin(np.arange(224)-x['F'][:,None],np.arange(16,28))
    assert period.sum()==7296 and np.sum(buy & period)==3648
    inputs,labels = [],[]
    for w,world in enumerate(W):
        A,B = x['A'][w],x['B'][w]
        info = buy & branch & ((A==x['phase'])!=(B==x['phase']))
        before = (info.cumsum(1)-info)==0
        for v in x['width'][w],x['action'][w,:,0]:
            eq(v[1,before],v[2,before])
        diag = dict(no_info=int((~(info&period).any(1)).sum()),never_info=int((~info.any(1)).sum()))
        for label,v in [('address',x['action'][w,:,0]),('width',x['width'][w])]:
            delays = []
            for j in range(96):
                if not (info[j]&period[j]).any():
                    continue
                chosen = buy[j]&period[j]
                positions = np.flatnonzero((v[1,j]!=v[2,j])[chosen])
                if len(positions):
                    delays.append(positions[0]-info[j,chosen].argmax())
            diag[label+'_lag_sum'] = sum(delays)
            diag[label+'_responded'] = len(delays)
            diag[label+'_missed_after_info'] = 96-len(delays)-diag['no_info']
        for m,mode in enumerate(M):
            role = np.broadcast_to(x['start'][:,None],buy.shape)
            a,b = A,B
            if m==1:
                role = role ^ after
            elif m==2:
                role = role ^ during
            elif m==3:
                a,b = (np.where(during,x[k][2],x[k][w]) for k in 'AB')
            action = x['action'][w,m]
            correct = np.where(action==role,a,b)==x['phase']
            hit = np.where(buy&low,correct,x['phase']==x['L'])
            width = x['width'][w,m,i,t]
            shifted = np.empty_like(width)
            shifted[ids] = width[ids].reshape(-1,2,4)[:,::-1,:].reshape(-1)
            donor = x['width'][w,(0,2,1,3)[m],i,t]
            pos = np.arange(len(i))
            for p,size in enumerate((width,4,12,32,None,shifted,donor)):
                address = action[p,i,t]
                obs = np.where(correct[p,i,t],1,-3)*np.where((address==0)==low[i,t],1,-1)
                features,rec = prev.a10.windows(obs,i,x['coin'][i,t])
                if p==4:
                    short,med,long = features[:,8:11].T
                    size = np.where((short*long<0)&(med*long<0),4,32)
                eq(address,rec[pos,np.searchsorted([4,12,32],size)])
                if not p:
                    eq(action[-1,i,t],rec[pos,np.searchsorted([4,12,32],donor)])
                    inputs.append(features[ids].reshape(224,48,14))
                    labels.append(width[ids].reshape(224,48))
            row = rows[world,mode]
            pick = action[0]==role
            seen = buy & period
            failures = sum(int((np.diff(col[valid].astype(int))<0).sum()) for col,valid in zip(pick,seen))
            reference = np.where(buy&low,.5*((a==x['phase']).astype(int)+(b==x['phase'])),x['L']==x['phase'])
            calc = dict(steps=period.sum(),payments=seen.sum(),unnecessary=failures,**diag,
                        missed_A=(~(pick&seen).any(1)).sum(),
                        fixed=(period & hit[0] & ~hit[-1]).sum(),spoiled=(period & ~hit[0] & hit[-1]).sum(),
                        width_changed=(width[period[i,t]]!=donor[period[i,t]]).sum(),
                        same_address=(seen & (action[0]==action[-1])).sum(),
                        width=width[period[i,t]].mean(),width_S=width[s17[i,t]].mean(),width_F=width[f17[i,t]].mean(),
                        A_post=pick[seen].mean(),A_all=pick[buy].mean(),A_S=pick[buy&s17].mean(),
                        net_S=hit[0,s17].mean(),coin_gain=(hit[0]-reference).mean())
            for p,key in enumerate(P):
                calc['post_'+key] = hit[p,period].mean()
                calc['all_'+key] = hit[p].mean()
            for duration in [4,12,24]:
                calc['one_gain_d'+str(duration)] = (hit[0].astype(int)-hit[-1])[period&(x['d'][:,None]==duration)].mean()
            assert set(row)==set(calc)|{'world','mode','seed','block'}
            close(list(calc.values()), [float(row[k]) for k in calc])
    lengths(inputs,labels,state)


def scores(rows):
    vals = {}
    def mean(k,m):
        return np.mean([float(r[k]) for r in rows if r['mode']==m])
    vals['stable_stay_S'] = mean('width_S','stable')-mean('width_S','stay')
    vals['stable_return_S'] = mean('width_S','stable')-mean('width_S','return')
    vals['stay_return_F'] = mean('width_F','stay')-mean('width_F','return')
    for m in M:
        vals['coin_'+m] = mean('coin_gain',m)
        vals['A_'+m] = mean('A_all',m)
        vals[m+'_accuracy'] = mean('post_net',m)
        for p in P[1:]:
            vals[m+'_vs_'+p] = mean('post_net',m)-mean('post_'+p,m)
    for p in P[1:6]:
        vals['both_vs_'+p] = np.mean([vals[m+'_vs_'+p] for m in M[1:3]])
        vals['stable_all_vs_'+p] = mean('all_net','stable')-mean('all_'+p,'stable')
    return vals


def family(est,reported,keys,clean):
    ranked = sorted(keys,key=lambda k:est[k]['p'])
    assert set(ranked)==set(reported)
    for i,key in enumerate(ranked):
        p = min(1.,max(est[k]['p']*(len(ranked)-j) for j,k in enumerate(ranked[:i+1])))
        close(p,reported[key]['p_holm'])
        assert reported[key]['passed']==(clean and p<=.05 and est[key]['low']>0)
    return all(r['passed'] for r in reported.values())


def audit(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = prev.table(folder,'blocks')
    table = {(int(r['block']),r['world'],r['mode']):r for r in rows}
    line = prev.table(folder,'lines')
    inp = prev.table(folder,'inputs')
    seed_table = {int(r['block']):r for r in inp}
    smoke = json.loads((folder/'versions.json').read_text())['smoke']
    seeds = [949901,949902] if smoke else list(range(941201,941214))
    assert len(table)==len(rows)==len(seeds)*24
    assert len(line)==3*len(seeds) and len(inp)==2*len(seeds)==len(seed_table)
    numeric,actions,widths = 0,0,0
    for s,seed in enumerate(seeds):
        for block in (seed,seed+20000):
            d = prev.a4.data(folder/f'events_{block}.npz')
            assert int(seed_table[block]['seed'])==seed
            weights = prev.verify_inputs(d,911101+s,seed_table[block])
            check_generation(d,block)
            cells = {(w,m):table[(block,w,m)] for w in W for m in M}
            assert all(int(r['seed'])==seed for r in cells.values())
            check_choices(d,weights,cells)
            numeric += len(d)
            actions += int((d['action']>=0).sum())
            widths += int((d['width']>0).sum())
        for world in W:
            vals = scores([r for r in rows if r['world']==world and int(r['seed'])==seed])
            one, = [r for r in line if r['world']==world and int(r['seed'])==seed]
            prev.verify_row(vals,one)
    print(numeric,'arrays,',actions,'paid decisions,',widths,'float32 length selections verified')
    print(len(inp),'input records,',len(rows),'block rows and',len(line),'line rows verified')
    if smoke:
        return
    summary = json.loads((folder/'summary.json').read_text())
    for w in W:
        group = [r for r in line if r['world']==w]
        for k,r in summary['worlds'][w]['estimates'].items():
            z = np.array([float(i[k]) for i in group])
            se = np.sqrt(((z-z.mean())**2).sum()/156)
            target = z.mean()+se*np.array([0,-2.1788128296634177,2.1788128296634177,-1.782287555649159,1.782287555649159])
            close([r[name] for name in ('mean','low','high','low90','high90')],target)
            close(r['p'],2*stdtr(12,-abs(z.mean())/se) if se else float(z.mean()==0))
            assert r['positive']==np.sum(z>0)
    z = summary['worlds']['null']['estimates']
    clean = all(max(abs(z[k]['low90']),abs(z[k]['high90']))<1 for k in ('stay_return_F','stable_stay_S','stable_return_S'))
    clean &= all(abs(z['coin_'+m]['mean'])<=.003 and .45<=z['A_'+m]['mean']<=.55 for m in M)
    assert clean==summary['null_ok']
    for w in W[:2]:
        head = summary['worlds'][w]
        est = head['estimates']
        keys = ['stay_vs_one','return_vs_one']
        passed = family(est,head['contrasts'],keys,clean)
        assert passed==head['primary']==summary['primary' if w=='strong' else 'transfer']
        assert head['meaningful']==(passed and min(est[k]['mean'] for k in keys)>=.003)
        assert head['lower_above_target']==(passed and min(est[k]['low'] for k in keys)>.003)
    assert summary['meaningful']==summary['worlds']['strong']['meaningful']
    practical = family(summary['worlds']['strong']['estimates'],summary['practical_contrasts'],
                       ['both_vs_'+p for p in P[1:6]],clean)
    assert summary['practical']==(summary['primary'] and practical)
    print('All interval bounds, Holm families, controls and conclusions verified.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    audit(Path(sys.argv[1]))
