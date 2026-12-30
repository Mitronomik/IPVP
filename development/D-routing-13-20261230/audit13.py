"""Independent reconstruction of model heads, proposals, predictions and budget controls."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import io
from itertools import combinations
import json
from pathlib import Path
import time
from unittest.mock import patch
import zipfile
import numpy as np
from route13 import OLD, archive, old, v, deploy, verify_sources
from run20 import code

METHODS = ('N','noQ','noM','static','A','H','V','R','J','S','one')
FEES = np.array([16090]*4+[15562,15259,14662,0,12288,12288,16090])
SEEDS = (53100001,54100001,55100001)
OFFSETS = np.array([100,201,202,203,204,301,302,303,304])
DIRECT = [(i,j) for i in range(3) for j in range(3) if i!=j]


def vector(base,cand,allowed,menus,width,difference,previous):
    di = DIRECT.index((base,cand))
    code = [float(di==i) for i in range(6)]
    return [*code,float(allowed),len(menus[base]&menus[cand]),width,difference,*previous],2*di+int(allowed)


def refit(net):
    seed = np.array([s+1000*i+OFFSETS for s in (50100001,51100001,52100001) for i in range(112)])
    np.testing.assert_array_equal(seed,net['training_seeds'])
    data = archive.read(OLD/'results')
    assert np.array_equal(data['inputs'],net['training_inputs'])
    rows,groups,targets = [],[],[]
    for key in zip(*np.where((data['kind']==1)&(data['base']!=data['candidate']))):
        a,b = int(data['base'][key]),int(data['candidate'][key])
        flag = data['allowed'][key]
        menus = [set(y.tolist()) for y in data['ids'][key]]
        width = len({frozenset(x) for x in menus})-1
        raw = [data[k][key] for k in ('p','q','d','b','p0','q0','d0','b0')]
        price = data['cost'][key]
        x,g = vector(a,b,flag,menus,width,price[b]-price[a],raw)
        rows.append(x)
        groups.append(g)
        targets.append(data['mse'][key][b]-data['mse'][key][a])
    x,c,y = map(np.asarray,(rows,groups,targets))
    center = np.average(x,axis=0)
    scale = np.maximum(1e-8,np.sqrt(np.average((x-center)**2,axis=0)))
    hidden = np.random.default_rng(53013001).standard_normal((18,24))/np.sqrt(18)
    np.testing.assert_allclose(net['hidden'],hidden,atol=1.e-14,rtol=0)
    np.testing.assert_allclose(net['center'],center,atol=1.e-14,rtol=0)
    np.testing.assert_allclose(net['scale'],scale,atol=1.e-14,rtol=0)
    act = np.tanh((x-center)/scale @ hidden)
    nonzero = abs(y)>1.e-10
    for i,mask in enumerate((np.ones(y.shape,bool),nonzero,y>1.e-10,y< -1.e-10)):
        target = (nonzero if i==0 else y>1.e-10 if i==1 else np.minimum(abs(y),.5))[mask]
        selector = c[mask]
        base = np.zeros(12)
        for k in range(12):
            values = target[selector==k]
            assert len(values)==net['sizes'][k,i]
            base[k] = (sum(values)+10.*np.mean(target))/(len(values)+10.)
        np.testing.assert_allclose(net['table'][:,i],base,rtol=0,atol=1.e-14)
        # Solve the augmented least-squares system directly instead of normal equations.
        design = np.vstack([act[mask],np.sqrt(50.)*np.eye(24)])
        output = np.r_[target-base[selector],np.zeros(24)]
        weights = np.linalg.lstsq(design,output,rcond=None)[0]
        np.testing.assert_allclose(net['heads'][:,i],weights,rtol=0,atol=1.e-12)


def independently(model,raw,ids,price,net,t,z,key):
    x = ((raw-model.center)/model.scale).clip(-5.,5.)
    state = np.r_[1.,x,np.tanh(x @ model.hidden)]
    menus = [set(a.tolist()) for a in ids]
    distinct = len({frozenset(x) for x in menus})-1
    assert distinct==z['width'][key]
    pairs = list(combinations(range(3),2))
    valid = np.array([menus[i]!=menus[j] for i,j in pairs])
    original = np.r_[0.,(state @ model.weights)*valid[:2]]
    p = (state @ model.gate).clip(0,1)*valid
    eff = (state @ model.effect).clip(-.1,.1)*valid
    score = np.zeros((3,3))
    for (i,j),val in zip(pairs,p*eff):
        score[i,j],score[j,i] = val,-val
    fee = price*.003/1.e6
    base = int(np.argmax(original-fee))
    assert base==z['base'][key]
    choices = [j for j in range(3) if menus[j]!=menus[base]]
    net_gain = score[base]-fee
    winner = max(choices,key=net_gain.__getitem__) if choices else base

    def inspect(cand,width,single):
        allow = net_gain[cand]-net_gain[base]>.00025
        assert allow==z['single_allowed' if single else 'allowed'][key]
        assert cand==z['single' if single else 'candidate'][key]
        risk = np.zeros(8)
        f = np.zeros(4)
        prior = np.zeros(4)
        if cand!=base:
            j = pairs.index(tuple(sorted((base,cand))))
            rev = int(base>cand)
            q,q0 = np.clip(state @ model.sign[:,j],0,1),model.sign_mean[j]
            if rev:
                q,q0 = 1.-q,1.-q0
            d,b = (state @ model.severity[:,j]).clip(0,.1)[[rev,1-rev]]
            d0,b0 = model.size_mean[j,[rev,1-rev]]
            risk[:] = p[j],q,d,b,model.frequency[j],q0,d0,b0
            vals,group = vector(base,cand,allow,menus,width,price[cand]-price[base],risk)
            corrected = (np.array(vals)-net['center'])/net['scale']
            prior = net['table'][group]
            f = np.clip(prior+np.tanh(corrected @ net['hidden']) @ net['heads'],0,[1.,1.,.5,.5])
        if not single:
            assert np.max(abs(prior-z['prior'][key]))<1.e-12
        assert np.max(abs(risk-z['single_risk' if single else 'risk'][key]))<1.e-12
        assert np.max(abs(f-z['single_forecast' if single else 'forecast'][key]))<1.e-12
        def select(w):
            a,h,d,b = w
            expected = a*(b-h*(b+d))
            return cand if expected>.00025+fee[cand]-fee[base] else base
        return [select(f),select([f[0],prior[1],f[2],f[3]]),select([*f[:2],*prior[2:]]),
                select(prior),select(risk[:4]) if allow else base,cand if allow else base,base,0,1,2]

    full = inspect(winner,distinct,False)
    alt = choices[t%2] if distinct==2 else winner
    other = inspect(alt,min(distinct,1),True)[0]
    return np.array([*full,other])


def inspect(path,net):
    with np.load(path,allow_pickle=False) as data:
        z = dict(data)
    s,start = map(int,path.stem.split('_'))
    calls = []
    orig = v.Window.scores
    def track(w,options):
        calls.append(len(options))
        return orig(w,options)
    records,books = [],set()
    for i,seeds in enumerate(z['seeds']):
        ranker,model = old.restore(z,i)
        assert np.array_equal(seeds,s+1000*(start+i)+OFFSETS)
        groups = defaultdict(list)
        losses = []
        prior_laws = set()
        for j,number in enumerate(seeds):
            seed = int(number)
            book = v.library(seed)
            books.add(tuple(sorted(book)))
            stream,meta = v.world(seed,book,j>=5)
            assert meta['hash']==z['inputs'][i,j].tobytes().hex()
            if j<5:
                prior_laws.update(tuple(sorted(x.split('+'))) for x in meta['laws'] if '+' in x)
                continue
            with patch.object(v.Window,'scores',track):
                for t,(kind,truth,x,y,target) in enumerate(stream):
                    key = (i,j-5,t)
                    assert kind==z['kind'][key]
                    w = v.Window(book,x[:48].copy(),y[:48].copy())
                    ids,raw = v.suggestions(w,ranker)
                    prices = v.prices(book,ids)
                    assert np.array_equal(ids,z['ids'][key])
                    assert np.array_equal(prices,z['cost'][key])
                    plans = independently(model,raw,ids,prices,net,t,z,key)
                    assert np.array_equal(plans,z['decision'][key])
                    before = len(calls)
                    pick,graph,price = deploy(book,x[:48].copy(),y[:48].copy(),ranker,model,net)
                    assert calls[before:]==[61]
                    assert (pick,price)==(plans[0],prices[pick])
                    assert np.array_equal(code(graph.keys,book),z['active'][key][pick])
                    err = z['mse'][key]
                    assert np.mean((graph.predict(x[64:])-target)**2)==err[pick]
                    if kind!=1:
                        continue
                    assert (tuple(sorted(meta['laws'][t].split('+'))) in prior_laws)==z['repeated'][key]
                    a,b = plans[6],z['candidate'][key]
                    if a!=b:
                        h = int(plans[5]!=a)
                        groups[h,a,b,int(prices[b]-prices[a])].append((pick!=a,err[a]-err[b]))
                    losses.append(err[plans]+.003*(prices[plans]+FEES)/1.e6)
        assert len(losses)==96
        movable,effective,perm = 0,0,0.
        for block in groups.values():
            total = sum(chosen for chosen,_ in block)
            if 0<total<len(block):
                movable += total
                effective += sum(chosen and abs(g)>1e-10 for chosen,g in block)
            perm += sum(g for chosen,g in block if chosen)-total*np.mean([g for _,g in block])
        records.append([s,start+i,*np.mean(losses,axis=0),movable,effective,perm/96])
    assert len(calls)==8*288 and len(books)==8*9
    return records,books


def wait(path,follow):
    if not follow:
        return
    for _ in range(1200):
        if path.exists() and (path.suffix!='.npz' or zipfile.is_zipfile(path)):
            if path.suffix=='.json':
                time.sleep(.5)
            return
        time.sleep(.5)
    raise TimeoutError(path)


def audit(folder,write,workers,follow):
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_sources()
    wait(folder/'network.npz',follow)
    with np.load(folder/'network.npz',allow_pickle=False) as data:
        net = dict(data)
    refit(net)
    print('Archived 336 trajectories verified. Augmented least-squares fit matched all four heads.',flush=True)
    training = {tuple(sorted(v.library(int(s)))) for s in net['training_seeds'].flat}
    records,books = [],set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = []
        for s in SEEDS:
            for i in range(0,48,8):
                path = folder/f'{s}_{i:02d}.npz'
                wait(path,follow)
                jobs.append((s,i,pool.submit(inspect,path,net)))
        for s,i,job in jobs:
            lines,book = job.result()
            records.extend(lines)
            books.update(book)
            print(s,i,'checked',flush=True)
    assert len(books)==1296 and len(records)==144
    assert not books&training
    wait(folder/'summary.json',follow)
    stats = json.loads((folder/'summary.json').read_text())
    rows = np.array(records)
    for i,name in enumerate(METHODS):
        assert abs(np.mean(rows[:,i+2])-stats['policies'][name]['loss'])<1.e-13
    match = stats['effects']['permutation']
    assert np.sum(rows[:,-3])==match['different']
    assert np.sum(rows[:,-2])==match['effective']
    draws = np.random.default_rng([53100001,1302]).integers(48,size=(20000,3,48))
    draws += 48*np.arange(3)[None,:,None]
    for i,name in enumerate([*METHODS,'permutation']):
        if i==0:
            continue
        gain = rows[:,-1] if name=='permutation' else rows[:,i+2]-rows[:,2]
        row = stats['gains'][name]
        ci = np.percentile(gain[draws].mean((1,2)),[2.5,97.5])
        np.testing.assert_allclose(ci,row['ci95'],atol=1.e-13,rtol=0.)
        np.testing.assert_allclose(gain.reshape(3,48).mean(1),row['by_series'],atol=1.e-13,rtol=0.)
    print('144 trajectories, 1296 distinct new libraries, no overlaps with',len(training),'training libraries.')
    print('41472 windows, old and new risk factors, 11 decisions, exactly one search of 61 graphs per deployed N.')
    print('All policy losses, paired intervals and exact conditional permutations agree.')
    lines = io.StringIO()
    table = csv.writer(lines,lineterminator='\n')
    table.writerow(['series','i',*['loss_'+k for k in METHODS],'movable','effective','permutation'])
    table.writerows(records)
    path = folder.parent/'trajectories.csv'
    if write:
        with path.open('x') as out:
            out.write(lines.getvalue())
    assert path.read_text()==lines.getvalue()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--follow',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    audit(args.folder,args.write,args.workers,args.follow)
