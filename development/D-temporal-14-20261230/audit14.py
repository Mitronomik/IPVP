"""Independent replay with frozen weights, cumulative sums and direct event counts."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import stdtr
import torch
from torch.nn.functional import linear

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT/'D-temporal-13-20261230'
if not PREV.exists():
    PREV = ROOT/'time13'
sys.path.insert(0,str(PREV))
import audit13 as prev

eq = np.testing.assert_array_equal
close = prev.close
W = ('strong','weak','null')
M = ('return_stable','return_switch','noise_stable','noise_switch')
P = ('net','w4','w12','w32','rule','shift','one4','one12','one32')
MAIN = ('keep_32_vs_4','keep_32_vs_12','keep_net_vs_4','keep_net_vs_12','resume','specificity','sequence')
PRACTICAL = ('all_vs_w4','all_vs_w12','all_vs_w32','all_vs_rule','all_vs_shift','switch_vs_w32')


def lengths(inputs,labels,state):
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


def observations(x,w,m):
    t = np.arange(224)
    brief = (t>=x['S'][:,None])&(t<x['F'][:,None])
    role = (x['start'][:,None] + (brief&(m<2)) + ((t>=x['G'][:,None])&(m%2==1)))%2
    source = lambda key:np.where((m>=2)&brief,x[key][2],x[key][w])
    a,b = source('A')==x['phase'],source('B')==x['phase']
    right = np.where(x['action'][w,m]==role,a,b)
    active = (x['confidence']<.75)&x['buy']
    good = np.where(active,right,x['phase']==x['L'])
    coin = np.where(active,.5*a+.5*b,x['phase']==x['L'])
    return role,right,active,good,coin


def full_sequences(action,good,active,keep,restart,lens):
    # Recover the counterfactual answer of an assigned window, one step at a time.
    rows = np.arange(96)[:,None]
    clock = np.arange(224)
    hit = good[6+(lens==12)+2*(lens==32),rows,clock]
    address = action[6+(lens==12)+2*(lens==32),rows,clock]
    hold = active&keep&(lens==32)
    retry = active&restart&(lens<32)
    maintain = hold & hit & (good[6]==False)&(good[7]==False)
    change = retry & hit & (good[8]==False)
    behavior = (hold & (address!=action[6]) & (address!=action[7])).any(1)
    behavior &= (retry & (address!=action[8])).any(1)
    return maintain.any(1)&change.any(1),behavior


def block(x,state,rows):
    i,t = np.where(x['buy'])
    ids = np.argsort(t,kind='stable')
    low = x['confidence']<.75
    keep = (np.arange(224)>=x['F'][:,None]) & (np.arange(224)<x['G'][:,None])
    restart = (np.arange(224)>=x['G'][:,None]) & (np.arange(224)<x['G'][:,None]+48)
    eq(x['G'],x['F']+32)
    assert keep.sum()==3072 and restart.sum()==4608
    inputs,labels = [],[]
    for w,world in enumerate(W):
        evidence = []
        row = Counter()
        sequences = []
        for m,mode in enumerate(M):
            role,right,active,good,coin = observations(x,w,m)
            action = x['action'][w,m]
            width = x['width'][w,m,i,t]
            shifted = np.empty_like(width)
            shifted[ids] = width[ids].reshape(-1,2,4)[:,::-1,:].reshape(-1)
            pos = np.arange(len(i))
            evidence.append(right[0])
            for p,size in enumerate((width,4,12,32,None,shifted)):
                address = action[p,i,t]
                obs = np.where(right[p,i,t],1,-3)*np.where((address==0)==low[i,t],1,-1)
                features,rec = prev.a10.windows(obs,i,x['coin'][i,t])
                if p==4:
                    short,med,long = features[:,8:11].T
                    size = np.where((short*long<0)&(med*long<0),4,32)
                eq(address,rec[pos,np.searchsorted([4,12,32],size)])
                if not p:
                    eq(action[6:,i,t].T,rec)
                    inputs.append(features[ids].reshape(224,48,14))
                    labels.append(width[ids].reshape(224,48))
            row['coin_'+mode] = good[0].mean()-coin.mean()
            row['A_'+mode] = np.mean(action[0,i,t]==role[i,t])
            def totals(mask):
                return good[:,mask].sum(1)
            now = totals(keep)
            future = totals(restart)
            for p in range(1,6):
                row['all_vs_'+P[p]] += now[0]+future[0]-now[p]-future[p]
            if m%2==0:
                row['stable'] += future[0]-future[8]
                continue
            row['keep_32_vs_4'] += now[8]-now[6]
            row['keep_32_vs_12'] += now[8]-now[7]
            row['keep_net_vs_4'] += now[0]-now[6]
            row['keep_net_vs_12'] += now[0]-now[7]
            row['resume'] += future[0]-future[8]
            row['switch_vs_w32'] += future[0]-future[3]
            twin = np.zeros_like(keep,np.int8)
            twin[i,t] = shifted
            a,c = full_sequences(action,good,active,keep,restart,x['width'][w,m])
            b,d = full_sequences(action,good,active,keep,restart,twin)
            sequences.append((a,b))
            for key,seq in [('seq_net',a),('seq_shift',b),('conflict_net',c),('conflict_shift',d)]:
                row[key] += seq.sum()
        for j in range(4):
            for k in range(j+1,4):
                cross = x['buy']&(evidence[j]!=evidence[k])
                prefix = cross.cumsum(1)==cross
                for a in (x['action'][w,:,0],x['width'][w]):
                    eq(a[j,prefix],a[k,prefix])
        net,control = np.stack(sequences,axis=1)
        row['useful'] = net.any(0).sum()
        row['different'] = (net!=control).any(0).sum()
        row['sequence'] = row['seq_net']-row['seq_shift']
        row['specificity'] = row['resume']-row['stable']
        prev.a11.verify_row(row,rows[world])
    lengths(inputs,labels,state)


def audit(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = prev.a11.table(folder,'blocks')
    table = {(int(r['block']),r['world']):r for r in rows}
    line = prev.a11.table(folder,'lines')
    inp = prev.a11.table(folder,'inputs')
    seed_table = {int(r['block']):r for r in inp}
    meta = json.loads((folder/'versions.json').read_text())
    smoke = meta['smoke']
    seeds = [1201301,1201302] if smoke else list(range(1201301,1201314))
    assert meta['seeds']==seeds and meta['threads']==1
    assert len(table)==len(rows)==len(seeds)*6
    assert len(line)==3*len(seeds) and len(inp)==2*len(seeds)==len(seed_table)
    numeric,actions,widths = 0,0,0
    for s,seed in enumerate(seeds):
        name = f'line_{seed}.npz'
        archive = prev.a4.data(folder/name)
        file = PREV/'results'/name
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        assert digest+'  results/'+name in (PREV/'SHA256SUMS').read_text().splitlines()
        numeric += len(archive)
        with np.load(file,allow_pickle=False) as old:
            state = {k[6:]:old[k] for k in old.files if k.startswith('train_')}
        for bi,n in enumerate((1601401,1701401)):
            key = n+s+(2000000 if smoke else 0)
            x = {k:v[bi] for k,v in archive.items()}
            assert int(seed_table[key]['seed'])==seed
            assert seed_table[key]['selector_sha256']==digest
            prev.verify_inputs(x,seed_table[key],840301+s)
            cells = {w:table[key,w] for w in W}
            assert all(int(r['seed'])==seed for r in cells.values())
            block(x,state,cells)
            actions += int((x['action']>=0).sum())
            widths += int((x['width']>0).sum())
        for world in W:
            group = [r for r in rows if r['world']==world and int(r['seed'])==seed]
            assert len(group)==2
            one, = [r for r in line if r['world']==world and int(r['seed'])==seed]
            for k in set(one)-{'seed','world'}:
                denom = 384
                if k.startswith(('coin_','A_')):
                    denom = 2
                if k in ('useful','different'):
                    denom = 1
                if k.startswith('keep_'):
                    denom *= 32
                if k in ('stable','resume','specificity','switch_vs_w32'):
                    denom *= 48
                if k.startswith('all_vs_'):
                    denom *= 160
                close(sum(float(r[k]) for r in group)/denom,float(one[k]))
    print(numeric,'arrays,',actions,'paid decisions incl. substitutions,',widths,'float32 length selections verified')
    print(len(inp),'input rows,',len(rows),'block rows,',len(line),'line rows verified.')
    if smoke:
        return
    summary = json.loads((folder/'summary.json').read_text())
    for w in W:
        group = [r for r in line if r['world']==w]
        info = summary['worlds'][w]
        for k,r in info['estimates'].items():
            z = np.array([float(i[k]) for i in group])
            se = np.sqrt(((z-z.mean())**2).sum()/156)
            target = z.mean()+se*np.array([0,-2.1788128296634177,2.1788128296634177,-1.782287555649159,1.782287555649159])
            close([r[name] for name in ('mean','low','high','low90','high90')],target)
            close(r['p'],2*stdtr(12,-abs(z.mean())/se) if se else float(z.mean()==0))
            assert r['positive']==np.sum(z>0)
        cov = info['coverage']
        for k in ('useful','different'):
            assert cov[k]==sum(int(r[k]) for r in group)
        assert cov['ok']==(min(cov['useful'],cov['different'])>=30)
    z = summary['worlds']['null']['estimates']
    clean = all(abs(z['coin_'+m]['mean'])<=.003 and .45<=z['A_'+m]['mean']<=.55 for m in M)
    assert clean==summary['null_ok']
    for w in W[:2]:
        head = summary['worlds'][w]
        passed = prev.a12.family(head['estimates'],head['contrasts'],MAIN,clean)
        assert (passed and head['coverage']['ok'])==head['primary']==summary['primary' if w=='strong' else 'transfer']
    practical = prev.a12.family(summary['worlds']['strong']['estimates'],summary['practical_contrasts'],PRACTICAL,clean)
    assert summary['practical']==(summary['primary'] and practical)
    print('All interval bounds, Holm families, controls and conclusions verified.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    audit(Path(sys.argv[1]))
