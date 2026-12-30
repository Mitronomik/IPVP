"""Verify observations, training examples, policy choices, paired tables and statistical tests."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import stdtr
import torch
from torch.nn.functional import linear

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT/'D-temporal-12-20261229'
if not PREV.exists():
    PREV = ROOT/'time12'
sys.path.insert(0,str(PREV))
import audit12 as a12

a11 = a12.prev
a10,a8,a4 = a11.a10,a11.a8,a11.a4
eq = np.testing.assert_array_equal
close = a12.close
W = ('strong','weak','null')
M = ('stay','return','noise')
P = ('net','w4','w12','w32','rule','shift','from_stay','from_return','from_noise')


def verify_inputs(x,entry,gid):
    digest = hashlib.sha256()
    for k,v in sorted(x.items()):
        digest.update(repr((k,v.shape,v.dtype.str)).encode('ascii')+v.tobytes())
    assert digest.hexdigest()==entry['events']
    file = a8.FOUR/'results'/f'weights_{gid}.npz'
    assert int(entry['gate'])==gid
    assert hashlib.sha256(file.read_bytes()).hexdigest()==entry['gate_sha256']
    assert entry['gate_sha256']+'  results/'+file.name in (a8.FOUR/'SHA256SUMS').read_text().splitlines()
    h = x['history'].reshape(-1,12)
    l,r = a4.recommend(h),a4.recommend(h[:,-3:])
    eq(l,x['L'].ravel())
    eq(r,x['R'].ravel())
    confidence = a4.forward(a4.data(file),'agent',a4.embedding(h,l),l==r)[:,0]
    np.testing.assert_allclose(confidence,x['confidence'].ravel(),rtol=0,atol=2e-6)
    a12.check_generation(x,int(entry['block']))


def lengths(inputs,labels,state):
    # Replay the exact float32 network from independently built prefix sums.
    batch = torch.tensor(np.stack(inputs,axis=1).reshape(224,432,14),dtype=torch.float32)
    expected = np.stack(labels,axis=1).reshape(224,432)
    for i,features in enumerate(batch):
        x = torch.cat((features,-features))
        for layer in ('0','2','4'):
            x = linear(x,torch.from_numpy(state[layer+'.weight']),torch.from_numpy(state[layer+'.bias']))
            if layer!='4':
                x = torch.tanh(x)
        scores = x.numpy().reshape(2,432,3).mean(0)
        eq(np.array([4,12,32])[scores.argmax(1)],expected[i])


def check_choices(x,state,rows):
    buy = x['buy']
    i,t = np.where(buy)
    ids = np.argsort(t,kind='stable')
    low = x['confidence']<.75
    after = np.arange(224)>=x['S'][:,None]
    lag = np.arange(224)-x['F'][:,None]
    period = (lag>=0)&(lag<76)
    during = period&(lag<16)
    late = (lag>=16)&(lag<28)
    assert period.sum()==7296 and np.sum(buy & period)==3648
    inputs,labels = [],[]
    for w,world in enumerate(W):
        evidence = []
        for m,mode in enumerate(M):
            role = x['start'][:,None]^(after & ((lag<0) if m==1 else True))
            a,b = (np.where(during & (m==2),x[k][2],x[k][w]) for k in 'AB')
            action = x['action'][w,m]
            correct = np.where(action==role,a,b)==x['phase']
            hit = np.where(buy&low,correct,x['phase']==x['L'])
            evidence.append(correct[0])
            width = x['width'][w,m,i,t]
            shifted = np.empty_like(width)
            shifted[ids] = width[ids].reshape(-1,2,4)[:,::-1,:].reshape(-1)
            pos = np.arange(len(i))
            for p,size in enumerate((width,4,12,32,None,shifted)):
                address = action[p,i,t]
                obs = np.where(correct[p,i,t],1,-3)*np.where((address==0)==low[i,t],1,-1)
                features,rec = a10.windows(obs,i,x['coin'][i,t])
                if p==4:
                    short,med,long = features[:,8:11].T
                    size = np.where((short*long<0)&(med*long<0),4,32)
                eq(address,rec[pos,np.searchsorted([4,12,32],size)])
                if not p:
                    for dm in range(3):
                        donor = x['width'][w,dm,i,t]
                        eq(action[6+dm,i,t],rec[pos,np.searchsorted([4,12,32],donor)])
                    inputs.append(features[ids].reshape(224,48,14))
                    labels.append(width[ids].reshape(224,48))
                    unanimous = (rec==rec[:,:1]).all(1)&period[i,t]
            row = rows[world,mode]
            pick = action[0]==role
            reference = np.where(buy&low,.5*((a==x['phase']).astype(int)+(b==x['phase'])),x['L']==x['phase'])
            calc = dict(post_unanimous=unanimous.sum(),late=width[late[i,t]].mean(),
                        A=pick[buy].mean(),coin=(hit[0]-reference).mean())
            for tag,mask in [('post',period),('during',during),('after',period&~during)]:
                calc[tag+'_steps'] = mask.sum()
                calc[tag+'_paid'] = (mask&buy).sum()
                calc[tag+'_width'] = width[mask[i,t]].mean()
                for p,name in enumerate(P):
                    key = tag+'_'+name
                    calc[key] = hit[p,mask].mean()
                    if p>=6:
                        change = (hit[0,mask].astype(int)-hit[p,mask])
                        calc[key+'_fixed'] = (change==1).sum()
                        calc[key+'_spoiled'] = (change==-1).sum()
                        calc[key+'_address_changed'] = (action[0,mask]!=action[p,mask]).sum()
                        calc[key+'_length_changed'] = (x['width'][w,m][mask]!=x['width'][w,p-6][mask]).sum()
            for duration in [4,12,24]:
                for j,name in enumerate(P):
                    calc[f'd{duration}_'+name] = hit[j,period&(x['d'][:,None]==duration)].mean()
            assert set(row)==set(calc)|{'world','mode','seed','block'}
            close(list(calc.values()), [float(row[k]) for k in calc])
        for m,j in ((0,1),(0,2),(1,2)):
            info = buy & (evidence[m]!=evidence[j])
            prefix = (info.cumsum(1)-info)==0
            for v in x['width'][w],x['action'][w,:,0]:
                eq(v[m,prefix],v[j,prefix])
    for v in x['action'][2],x['width'][2]:
        eq(v[0],v[2])
    lengths(inputs,labels,state)


def scores(rows):
    vals = {}
    def mean(k,m):
        return np.mean([float(r[k]) for r in rows if r['mode']==m])
    vals['stay_return_F'] = mean('late','stay')-mean('late','return')
    for m in M:
        vals['coin_'+m] = mean('coin',m)
        vals['A_'+m] = mean('A',m)
        vals['accuracy_'+m] = mean('post_net',m)
        for p in P[1:]:
            vals[m+'_vs_'+p] = mean('post_net',m)-mean('post_'+p,m)
    for p in P[1:6]:
        vals['all_vs_'+p] = np.mean([vals[m+'_vs_'+p] for m in M])
    return vals


def audit(folder):
    assert __debug__
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = a11.table(folder,'blocks')
    table = {(int(r['block']),r['world'],r['mode']):r for r in rows}
    line = a11.table(folder,'lines')
    inp = a11.table(folder,'inputs')
    seed_table = {int(r['block']):r for r in inp}
    meta = json.loads((folder/'versions.json').read_text())
    smoke = meta['smoke']
    seeds = [1299301,1299302] if smoke else list(range(1201301,1201314))
    assert meta['seeds']==seeds and meta['threads']==1
    assert len(table)==len(rows)==len(seeds)*18
    assert len(line)==3*len(seeds) and len(inp)==2*len(seeds)==len(seed_table)
    numeric,actions,widths = 0,0,0
    for s,seed in enumerate(seeds):
        archive = a4.data(folder/f'line_{seed}.npz')
        numeric += len(archive)
        state = {k[6:]:v for k,v in archive.items() if k.startswith('train_')}
        first,second = (seed_table[k+seed] for k in (200000,300000))
        for name in ('school','samples','training','gate','gate_sha256'):
            assert first[name]==second[name]
        if not smoke:
            a10.verify_training(state,dict(training_seed=first['school'],training_examples=first['samples']),seed)
        for bi,block in enumerate((seed+200000,seed+300000)):
            d = {k:v[bi] for k,v in archive.items() if not k.startswith('train_')}
            assert int(seed_table[block]['seed'])==seed
            verify_inputs(d,seed_table[block],840301+s)
            cells = {(w,m):table[(block,w,m)] for w in W for m in M}
            assert all(int(r['seed'])==seed for r in cells.values())
            check_choices(d,state,cells)
            actions += int((d['action']>=0).sum())
            widths += int((d['width']>0).sum())
        for world in W:
            vals = scores([r for r in rows if r['world']==world and int(r['seed'])==seed])
            one, = [r for r in line if r['world']==world and int(r['seed'])==seed]
            a11.verify_row(vals,one)
    print(numeric,'arrays,',actions,'paid decisions incl. substitutions,',widths,'float32 length selections verified')
    print(len(inp),'input rows,',len(rows),'block rows,',len(line),'line rows verified.')
    if smoke:
        return
    print(len(seeds)*384*96*6,'training examples and',len(seeds)*1500,'minibatches verified from traces.')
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
    clean = max(abs(z['stay_return_F'][k]) for k in ('low90','high90'))<1
    clean &= all(abs(z['coin_'+m]['mean'])<=.003 and .45<=z['A_'+m]['mean']<=.55 for m in M)
    assert clean==summary['null_ok']
    for w in W[:2]:
        head = summary['worlds'][w]
        est = head['estimates']
        keys = [m+'_vs_from_'+d for m in M for d in M if m!=d]
        passed = a12.family(est,head['contrasts'],keys,clean)
        assert passed==head['primary']==summary['primary' if w=='strong' else 'transfer']
        assert head['meaningful']==(passed and min(est[k]['mean'] for k in keys)>=.003)
    assert summary['meaningful']==summary['worlds']['strong']['meaningful']
    practical = a12.family(summary['worlds']['strong']['estimates'],summary['practical_contrasts'],
                           ['all_vs_'+p for p in P[1:6]]+[m+'_vs_w32' for m in M],clean)
    assert summary['practical']==(summary['primary'] and practical)
    print('All interval bounds, Holm families, controls and conclusions verified.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    audit(Path(sys.argv[1]))
