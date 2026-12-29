"""Reconstruct choices from frozen heads, including on rejected examples."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from unittest.mock import patch
from pathlib import Path
import argparse
import csv
import io
import json
import time
import zipfile
import numpy as np
from route12 import old, deploy, v, verify_sources, files
from run20 import code

METHOD = ('A','half','cal','train','H','V','R','J','S','X')
CHARGE = np.array([15562]*4+[15259,14662,0,12288,12288,15562])
DOMAINS = ('all','accepted','rejected')


def rechoose(model, features, ids, costs, cal, remaining):
    z = ((features-model.center)/model.scale).clip(-5.,5.)
    h = np.r_[1., z, np.tanh(z @ model.hidden)]
    sets = list(map(set,ids))
    valid = np.array([a!=b for a,b in combinations(sets,2)])
    original = np.r_[0.,(h @ model.weights)*valid[:2]]
    change = (h @ model.gate).clip(0,1)*valid
    conditional = (h @ model.effect).clip(-.1,.1)*valid
    pair = list(combinations(range(3),2))
    benefit = np.zeros((3,3))
    for (i,j),val in zip(pair,change*conditional):
        benefit[i,j],benefit[j,i] = val,-val
    fee = .003*costs/1.e6
    base = int(np.argmax(original-fee))
    ids_alt = [i for i in range(3) if sets[i]!=sets[base]]
    values = benefit[base]-fee
    cand = max(ids_alt,key=values.__getitem__) if ids_alt else base
    admitted = values[cand]-values[base]>.00025
    if cand==base:
        p,q,d,b,p0,q0,d0,b0,qcal = [0.]*9
    else:
        j = pair.index(tuple(sorted((base,cand))))
        rev = int(cand<base)
        p,p0 = change[j],model.frequency[j]
        q,q0 = np.clip(np.dot(model.sign[:,j],h),0.,1.),model.sign_mean[j]
        if rev:
            q,q0 = 1.-q,1.-q0
        d0,b0 = model.size_mean[j,[rev,1-rev]]
        d,b = np.clip(np.dot(h,model.severity[:,j]),0.,.1)[[rev,1-rev]]
        qcal = cal[base,cand]
    scores = dict(p=p,q=q,d=d,b=b,p0=p0,q0=q0,d0=d0,b0=b0,qcal=qcal)
    def accept(harm):
        return p*((1.-harm)*b-harm*d) - (fee[cand]-fee[base])>.00025
    a = cand if admitted else base
    plans = [a if accept(value) else base for value in (q,.5,qcal,q0)]
    extra = cand if not admitted and remaining and accept(q) else plans[0]
    return np.array([*plans,a,base,0,1,2,extra]),cand,scores


def inspect(z,i,seen_books,table):
    ranker, model = old.restore(z,i)
    _, only = old.restore(z,i)
    del only.sizes,only.split
    original = v.Window.scores
    calls = []
    def measured(w, choices):
        calls.append(len(choices))
        return original(w,choices)
    groups = defaultdict(list)
    losses = []
    prior_laws = set()
    seen = []
    scoresums = np.zeros(2)
    counts = np.zeros((3,3,3,3),int)
    for j,number in enumerate(z['seeds'][i]):
        seed = int(number)
        book = v.library(seed)
        seen_books.add(tuple(sorted(book)))
        stream,meta = v.world(seed,book,j>=5)
        assert meta['hash']==z['inputs'][i,j].tobytes().hex()
        if j<5:
            prior_laws.update(tuple(sorted(x.split('+'))) for x in meta['laws'] if '+' in x)
            continue
        remaining = 3
        with patch.object(v.Window,'scores',measured):
            for t,(kind,truth,x,y,target) in enumerate(stream):
                key = (i,j-5,t)
                assert kind==z['kind'][key]
                w = v.Window(book,x[:48].copy(),y[:48].copy())
                ids,vector = v.suggestions(w,ranker)
                prices = v.prices(book,ids)
                assert np.array_equal(ids,z['ids'][key])
                assert np.array_equal(prices,z['cost'][key])
                plans,cand,scores = rechoose(model,vector,ids,prices,table,remaining)
                assert np.array_equal(plans,z['decision'][key])
                base = plans[5]
                allowed = plans[4]!=base
                assert cand==z['candidate'][key] and base==z['base'][key]
                assert allowed==z['allowed'][key]
                for name,value in scores.items():
                    assert abs(value-z[name][key])<1.e-12
                before = len(calls)
                pick,graph,price,left = deploy(book,x[:48].copy(),y[:48].copy(),ranker,only,
                                               table,remaining,mode='X')
                remaining -= int(plans[-1]!=plans[0])
                assert remaining==left and 0<=left<=3
                assert calls[before:]==[61]
                assert (pick,price)==(plans[-1],prices[pick])
                assert np.array_equal(code(graph.keys,book),z['active'][key][pick])
                err = z['mse'][key]
                assert np.mean((graph.predict(x[64:])-target)**2)==err[pick]
                if kind!=1:
                    continue
                if cand!=base:
                    change = err[cand]-err[base]
                    outcome = 0 if change< -1.e-10 else 1 if change>1.e-10 else 2
                    for idx in (0,1 if allowed else 2):
                        counts[idx,outcome,base,cand]+=1
                    groups[bool(allowed),base,cand,int(prices[cand]-prices[base])].append(
                        (plans[-1]!=base,-change))
                    if allowed and outcome!=2:
                        for k,alternative in enumerate((.5,table[base,cand])):
                            scoresums[k] += (alternative-outcome)**2 - (scores['q']-outcome)**2
                losses.append(err[plans]+.003*(prices[plans]+CHARGE)/1.e6)
                seen.append(tuple(sorted(meta['laws'][t].split('+'))) in prior_laws)
                assert seen[-1]==z['repeated'][key]
    assert len(losses)==96 and len(calls)==288
    movable = np.zeros(2,int)
    effective = np.zeros(2,int)
    shuffled = np.zeros(2)
    for (flag,*_),block in groups.items():
        k = 0 if flag else 1
        m = sum(int(t) for t,_ in block)
        if 0<m<len(block):
            movable[k] += m
            effective[k] += sum(bool(t and abs(g)>1e-10) for t,g in block)
        shuffled[k] += sum(g for t,g in block if t)-m*np.mean([g for _,g in block])
    return [*np.mean(losses,axis=0),sum(seen),*counts.sum((2,3)).ravel(),
            *scoresums/96,*movable,*effective,*shuffled/96],counts


def chunk(path,table):
    if not __debug__:
        raise RuntimeError('Assertions required')
    with np.load(path,allow_pickle=False) as data:
        z = dict(data)
    series,start = map(int,path.stem.split('_'))
    assert z['seeds'].shape==(8,9)
    for k,seeds in enumerate(z['seeds']):
        assert tuple(seeds)==tuple(series+1000*(start+k)+j
                                   for j in (100,201,202,203,204,301,302,303,304))
    books = set()
    rows,counts = zip(*(inspect(z,i,books,table) for i in range(8)))
    return books,rows,np.sum(counts,axis=0)


def wait(path,follow):
    if follow:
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
    lines = io.StringIO()
    table = csv.writer(lines,lineterminator='\n')
    table.writerow(['set','series','i',*['loss_'+name for name in METHOD],'repeated',
                    *[s+'_'+out for s in DOMAINS for out in ('better','worse','tied')],
                    'Q_half','Q_cal','movable_A','movable_X','effective_A','effective_X',
                    'permutation_A','permutation_X'])
    earlier = {tuple(sorted(v.library(s+1000*i+j))) for s in (40100001,41100001,42100001)
               for i in range(112) for j in (100,201,202,203,204,301,302,303,304)}
    cal = np.full((3,3),.5)
    all_books = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for is_cal in (True,False):
            pending = []
            books = set()
            records = []
            counts = np.zeros((3,3,3,3),int)
            for s,i,path in files(folder,is_cal):
                wait(path,follow)
                pending.append((s,i,pool.submit(chunk,path,cal)))
            for s,i,future in pending:
                data,rows,c = future.result()
                books.update(data)
                counts += c
                for j,row in enumerate(rows):
                    table.writerow(['calibration' if is_cal else 'exam',s,i+j,*row])
                    records.append(row)
                print(s,i,'checked',flush=True)
            assert len(books)==9*len(records)
            all_books.append(books)
            if is_cal:
                assert len(records)==32
                wait(folder/'calibration.json',follow)
                stored = json.loads((folder/'calibration.json').read_text())
                for name,(better,worse,tied) in zip(DOMAINS,counts):
                    n = better+worse
                    p = (1+worse)/(2+n)
                    assert dict(n=n.tolist(),worse=worse.tolist(),prob=p.tolist())==stored[name]
                    if name=='accepted':
                        cal = p
    assert len(records)==336 and not (all_books[0]&all_books[1])
    wait(folder/'summary.json',follow)
    stats = json.loads((folder/'summary.json').read_text())
    for name,c in zip(DOMAINS,counts):
        row = stats['scores'][name]
        assert int(c.sum())==row['n']
        assert row['outcomes']==dict(zip(('better','worse','tied'),c.sum((1,2))))
    data = np.asarray(records)
    avg = data.mean(0)
    assert int(data[:,10].sum())==stats['repeated_pairs']
    for i,name in enumerate(METHOD):
        assert abs(avg[i]-stats['policies'][name]['loss'])<1.e-13
    index = np.random.default_rng([50100001,1202]).integers(112,size=(20000,3,112))
    index += np.arange(3)[None,:,None]*112
    def verify(gain,record):
        ci = np.percentile(gain[index].mean((1,2)),[2.5,97.5])
        means = gain.reshape(3,112).mean(1)
        np.testing.assert_allclose(ci,record['ci95'],rtol=0,atol=1.e-13)
        np.testing.assert_allclose(means,record['by_series'],rtol=0,atol=1.e-13)
        assert np.count_nonzero(means>0)==record['wins']
    for j,key in enumerate(('half','cal')):
        verify(data[:,20+j],stats['scores']['accepted']['gains'][key])
    for j,key in enumerate(METHOD[1:],1):
        verify(data[:,j]-data[:,0],stats['gains'][key])
    for j,perm in enumerate((stats['permutation'],stats['extra']['bypass_permutation'])):
        assert data[:,22+j].sum()==perm['movable']
        assert data[:,24+j].sum()==perm['effective']
        verify(data[:,26+j],perm['gain'])
    print('Independent scoring: 32 calibration and 336 held-out trajectories.')
    print('Calibration, selection states, forecast orientation and ten decisions verified.')
    print('X isolated search checked in',len(all_books[0]|all_books[1])*32,'windows at 61 graphs each.')
    print('Distinct libraries in calibration and exam:',len(all_books[0]),len(all_books[1]))
    print('Shared libraries with round 11:',len((all_books[0]|all_books[1])&earlier))
    print('Policy losses, paired intervals and exact budget-matched means agree.')
    path = folder.parent/'trajectories.csv'
    if write:
        with path.open('x') as out:
            out.write(lines.getvalue())
    assert path.read_text()==lines.getvalue()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--write',action='store_true')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--follow',action='store_true')
    args = p.parse_args()
    audit(args.folder,args.write,args.workers,args.follow)
