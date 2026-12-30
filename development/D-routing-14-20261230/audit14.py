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
from route14 import old, v, deploy, earlier, prev
from route13 import OLD, archive
from run20 import code

METHODS = ('T','F','K','H','N','V')
FEES = np.array([16522,16522,15259,15259,16090,14662])
SEEDS = (56100001,57100001,58100001)
OFFSETS = np.array([100,201,202,203,204,301,302,303,304])
DIRECT = [(i,j) for i in range(3) for j in range(3) if i!=j]


def vector(base,cand,allowed,menus,width,difference,previous):
    di = DIRECT.index((base,cand))
    code = [float(di==i) for i in range(6)]
    return [*code,float(allowed),len(menus[base]&menus[cand]),width,difference,*previous],2*di+int(allowed)


def refit(net):
    seed = np.array([s+1000*i+OFFSETS for s in (50100001,51100001,52100001) for i in range(112)])
    np.testing.assert_array_equal(seed,net['old_training_seeds'])
    data = archive.read(OLD/'results')
    assert np.array_equal(data['inputs'],net['old_training_inputs'])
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

    mask = np.random.default_rng(56014001).random(15843)<.5
    np.testing.assert_array_equal(mask,net['mask'])
    h = np.random.default_rng(56014002).standard_normal((19,48))/np.sqrt(19)
    for prefix,use in (('',mask),('full_',np.ones(len(mask),bool))):
        xx = np.column_stack((x[use].repeat(2,axis=0),np.tile([.001,0.],int(use.sum()))))
        target = (-y[use].repeat(2)-xx[:,9]*.003/1.e6-xx[:,-1])>1.e-10
        mu = np.mean(xx,axis=0)
        std = np.maximum(1.e-8,np.sqrt(np.mean((xx-mu)**2,axis=0)))
        a = np.column_stack((np.tanh((xx-mu)/std @ h),np.ones(len(xx))))
        coef = np.linalg.lstsq(np.vstack([a,np.sqrt(10)*np.eye(48,49)]),np.r_[target.astype(float),np.zeros(48)],rcond=None)[0]
        for k,r in [('hidden',h),('center',mu),('scale',std),('coef',coef)]:
            np.testing.assert_allclose(r,net[prefix+k],rtol=0,atol=2.e-12)


def classify(net,x,prefix):
    inputs = np.column_stack(([x,x],[.001,0.]))
    norm = (inputs-net[prefix+'center'])/net[prefix+'scale']
    a = np.column_stack((np.tanh(norm @ net[prefix+'hidden']),np.ones(2)))
    return np.clip(a @ net[prefix+'coef'],0,1)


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

        if not single:
            assert allow==z['allowed'][key]
            assert cand==z['candidate'][key]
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

            corrected = (np.array(vals)-net['old_center'])/net['old_scale']
            prior = net['old_table'][group]
            f = np.clip(prior+np.tanh(corrected @ net['old_hidden']) @ net['old_heads'],0,[1.,1.,.5,.5])
            t1 = classify(net,vals,'')
            t2 = classify(net,vals,'full_')
        else:
            t1,t2 = np.zeros((2,2))
            vals = np.zeros(18)
        if not single:
            for tag,calc in [('score',t1),('full_score',t2),('forecast',f),('features',vals)]:
                assert np.max(abs(calc-z[tag][key]))<1.e-12
        if single:
            return t1
        a1,h1,d1,b1 = f
        cost = np.array([.001,0.])+fee[cand]-fee[base]
        old = a1*(b1-h1*(b1+d1))>.00025+cost
        return np.where([t1>.5,t2>.5,cost< -1.e-10,[allow,allow],old,[False,False]],cand,base)

    full = inspect(winner,distinct,False)
    if distinct==2:
        first,last = choices[::1-2*(t%2)]
        narrow = inspect(first,1,True)
        extra = inspect(last,1,True)
        assert np.max(abs(np.stack([narrow,extra])-z['menu'][key]))<1.e-12
        act = np.where(narrow>.5,first,base)
        wide = np.where((extra>.5)&(extra>narrow),last,act)
        assert np.array_equal(act,z['narrow'][key]) and np.array_equal(wide,z['wide'][key])
    return full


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

                    err = z['mse'][key]
                    before = len(calls)
                    picks = []
                    for phase,fee in enumerate((.001,0.)):
                        pick,graph,price = deploy(book,x[:48].copy(),y[:48].copy(),ranker,model,net,fee)
                        assert (pick,price)==(plans[0,phase],prices[pick])
                        assert np.array_equal(code(graph.keys,book),z['active'][key][pick])
                        assert np.mean((graph.predict(x[64:])-target)**2)==err[pick]
                        picks.append(pick)
                    assert calls[before:]==[61,61]
                    if kind!=1:
                        continue
                    assert (tuple(sorted(meta['laws'][t].split('+'))) in prior_laws)==z['repeated'][key]
                    a,b = plans[5,0],z['candidate'][key]
                    if a!=b:
                        groups[a,b,int(prices[b]-prices[a]),picks[0]!=a].append((picks[1]!=a,err[a]-err[b]))
                    value = err[plans]+.003*(prices[plans]+FEES[:,None])/1.e6+(plans!=a)*[.001,0.]
                    losses.append(value.mean(axis=1))
        assert len(losses)==96
        movable,effective,perm = 0,0,0.
        for block in groups.values():
            total = sum(chosen for chosen,_ in block)
            if 0<total<len(block):
                movable += total
                effective += sum(chosen and abs(g)>1e-10 for chosen,g in block)
            perm += sum(g for chosen,g in block if chosen)-total*np.mean([g for _,g in block])
        records.append([s,start+i,*np.mean(losses,axis=0),movable,effective,perm/192])
    assert len(calls)==8*288*2 and len(books)==8*9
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
    oldnet=earlier()
    wait(folder/'network.npz',follow)
    with np.load(folder/'network.npz',allow_pickle=False) as data:
        net = dict(data)
    for tag,vec in oldnet.items():
        np.testing.assert_array_equal(net["old_"+tag],vec)
    refit(net)
    print('Archived 336 trajectories verified. Augmented least-squares fit matched the two new heads.',flush=True)
    training = {tuple(sorted(v.library(int(s)))) for s in net['old_training_seeds'].flat}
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
    match = stats['effects']
    assert np.sum(rows[:,-3])==match['different']
    assert np.sum(rows[:,-2])==match['effective']
    draws = np.random.default_rng([56100001,1402]).integers(48,size=(20000,3,48))
    draws += 48*np.arange(3)[None,:,None]
    for i,name in enumerate([*METHODS,'permutation']):
        if i==0:
            continue
        gain = rows[:,-1] if name=='permutation' else rows[:,i+2]-rows[:,2]
        row = stats['tests'][name]
        ci = np.percentile(gain[draws].mean((1,2)),[2.5,97.5])
        np.testing.assert_allclose(ci,row['ci95'],atol=1.e-13,rtol=0.)
        np.testing.assert_allclose(gain.reshape(3,48).mean(1),row['by_series'],atol=1.e-13,rtol=0.)
    print('144 trajectories, 1296 distinct new libraries, no overlaps with',len(training),'training libraries.')
    print('41472 windows, paired forecasts, 12 decisions, exactly one search of 61 graphs per deployed T decision.')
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
