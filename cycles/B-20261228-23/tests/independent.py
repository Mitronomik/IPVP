"""Recompute payoffs, identification, all exact design bounds and frozen decisions.
No imports from the experiment. NumPy and Python standard library only.
"""
import csv,hashlib,io,itertools,json,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
P=np.array(list(itertools.combinations(range(8),2)))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def unpack(p):
    with zipfile.ZipFile(p) as z:
        assert not z.testzip()
        return json.loads(z.read('metadata.json')),{k[:-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False)
            for k in z.namelist() if k.endswith('.npy')}

def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2.e-10)

def inputs(h,act,y=None):
    idx=np.arange(len(h))
    i,j=P[act].T
    f=[h[idx,:,i],h[idx,:,j]]
    if y is not None:
        f.append(np.tile(y[:,None],(1,4)))
    v=2.*np.stack(f,-1)-1
    v[act<0]=0
    return v

def forward(d,tag,x):
    def w(name):
        return d[tag+'_model_'+name]
    mid=np.tanh(np.einsum('ijk,kl->ijl',x,w('u'))+w('c'))
    base=np.sum(mid,1)/4
    if tag=='answer':
        ref=np.pad(mid,((0,0),(0,1),(0,0)))
        v=np.tile(base[:,None,:],(1,5,1))
        flag=np.tile(np.array([-1.,-1.,-1.,-1.,1.])[None,:,None],(len(x),1,1))
        base=np.concatenate([v,ref,flag],axis=2)
    return np.tanh(base@w('w')+w('b'))@w('v')+w('a')[0]

def probe(d,h,act,y,tag):
    prev=inputs(h,act,y)
    preds=[]
    for j in range(len(P)):
        x=np.concatenate([prev,inputs(h,np.full(len(act),j))],2)
        preds.append(forward(d,tag,x))
    q=np.stack(preds,1)
    q[act[:,None]==np.arange(28)]=-np.inf
    return q.argmax(1),q.max(1)

def answer(d,h,a,y,b,z):
    return forward(d,'answer',np.concatenate([inputs(h,a,y),inputs(h,b,z)],2))

def check_train(d,meta):
    digest=hashlib.sha256()
    for tag,n in [('answer',65536),('last',49152),('first',32768)]:
        for k in sorted(k for k in d if k.startswith(tag+'_model_')):
            digest.update(d[k].tobytes())
        v={k[len(tag)+1:]:a for k,a in d.items() if k.startswith(tag+'_')}
        assert v['h'].shape==(n,4,6)
        pair=np.array(list(itertools.combinations(range(6),2)))
        assert (v['a']!=v['b']).all()
        active=v['h'][np.arange(n),v['truth']]
        for act,response in [('a','y'),('b','z')]:
            idx=v[act]
            u,w=pair[idx].T
            equal(v[response],(idx>=0)&active[np.arange(n),u]&active[np.arange(n),w])
        equal(v['reward'],np.where(v['guess']==4,0,np.where(v['guess']==v['truth'],1,-2)))
    assert digest.hexdigest()==meta['weights']

def check_panel(d,row):
    h=d['board']
    assert h.shape==(384,4,8)
    table=h[:,:,P[:,0]]&h[:,:,P[:,1]]
    # Each first test partitions worlds. Optimize the second for each branch independently.
    total=[]
    branches=[]
    for val in (0,1):
        reach=(table==val).astype('i2')
        cnt=reach.transpose(0,2,1)@table.astype('i2')
        unique=((cnt==1).astype(int)+(reach.sum(1)[:,:,None]-cnt==1))
        total.append(unique)
        branches.append(unique.max(-1))
    fixed=total[0]+total[1]
    equal(fixed.max((1,2)),np.full(len(h),2))
    equal(fixed[np.arange(len(h)),*d['fixed'].T],np.full(len(h),2))
    equal((branches[0]+branches[1]).max(1),np.repeat([4,2,2],128))
    full=(table[:,:,None,:]==table[:,None,:,:]).all(-1).sum(-1)
    equal(np.sort(full,1),np.repeat([[1]*4,[1]*4,[1,1,2,2]],128,axis=0))
    assert np.all(table[:256].any(2).sum(1)>=3)
    ix=np.arange(len(h))[:,None]
    truth=np.arange(4)[None,:]
    rows=np.repeat(h,4,axis=0)
    missing=np.full(len(rows),-1)
    x0=probe(d,rows,missing,missing,'first')[0]
    single=probe(d,rows,missing,missing,'last')[0]
    for name in ['active','one','random_pair_trial','static','fixed_trial','wrong_branch','noise']:
        a,y,b,z,guess=d[name].transpose(2,0,1).astype(int)
        equal(y,table[ix,truth,a]&(a!=-1))
        equal(z,table[ix,truth,b]^(d['fault'][:,None] if name=='noise' else False))
        assert np.all(a!=b)
        if name in ['active','wrong_branch','noise']:
            equal(a.ravel(),x0)
            select=1-y if name=='wrong_branch' else y
            equal(b.ravel(),probe(d,rows,x0,select.ravel(),'last')[0])
        if name=='one':
            equal(b.ravel(),single)
        q=answer(d,rows,a.ravel(),y.ravel(),b.ravel(),z.ravel())
        equal(q.argmax(1),guess.ravel())
        consistent=np.zeros_like(a)
        for t in range(4):
            consistent+=((a==-1)|(table[ix,t,a]==y))&(table[ix,t,b]==z)
        assert name=='noise' or (consistent>=1).all()
        for k,key in enumerate(['fork','budget','alias']):
            prefix=key+'_'+name.replace('_trial','')+'_'
            use=d['group']==k
            equal(float(row[prefix+'identified']),((consistent==1)&(guess==truth))[use].mean())
            equal(float(row[prefix+'wrong']),((guess<4)&(guess!=truth))[use].mean())
            equal(float(row[prefix+'refuse']),(guess==4)[use].mean())
        if name=='active':
            equal(float(row['false_certainty']),(guess[consistent>1]<4).mean())
            equal(float(row['false_refusal']),(guess[consistent==1]==4).mean())
            equal(float(row['indistinguishable_refusal']),(guess[full>1]==4).mean())
            equal(float(row['alias_others_identified']),((guess==truth)&(consistent==1))[(full==1)&(d['group'][:,None]==2)].mean())

def check_twins(d,v,row):
    h=v['board']
    equal(h[:,0].sum(1),h[:,1].sum(1))
    assert (h.sum(-1)==3).all()
    equal(v['y'][:,0],v['y'][:,1])
    table=h[:,:,:,P[:,0]]&h[:,:,:,P[:,1]]
    a=v['action'].repeat(8)
    truth=np.tile(np.arange(4),len(h)*2)
    obs=table.reshape(-1,28)
    equal(obs[np.arange(len(a)),a],v['y'].ravel())
    rooms=h.reshape(-1,4,8).repeat(4,0)
    y=v['y'].ravel()
    stop=answer(d,rooms,np.full_like(a,-1),np.zeros_like(y),a,y)
    equal(stop,v['values'].reshape(-1,5))
    equal(stop.argmax(1),v['now'].ravel())
    b,q=probe(d,rooms,a,y,'last')
    equal(b,v['second'].ravel())
    equal(q,v['next_value'].ravel())
    for name,price in [('buy',.25),('high',1.25)]:
        equal(q-price>stop.max(1),v[name].ravel())
    can=(table[:,:,:,None,:]==table[:,:,None,:,:]).all(4).sum(3)==1
    assert (can.sum(1)==1).all()
    for choice,resp,guess in [(b,'z','after'),(v['random'].repeat(8),'random_y','other')]:
        z=obs[np.arange(len(a)),choice]
        equal(z,v[resp].ravel())
        equal(answer(d,rooms,a,y,choice,z).argmax(1),v[guess].ravel())
    sep=((v['y'][:,:,:,None]==v['y'][:,:,None,:])&
         (v['z'][:,:,:,None]==v['z'][:,:,None,:])).sum(3)==1
    good=v['buy']&sep&(v['after']==np.arange(4))
    no=(~v['buy'])&(v['now']==4)
    equal(good[can].mean(),float(row['available_identified']))
    equal(no[~can].mean(),float(row['blocked_stop']))
    equal(((good&can)|(no&~can)).all(1).mean(),float(row['pair']))

def logs(which):
    vals={}
    for name in which:
        for line in (ROOT/f'audit/{name}.log').read_text().splitlines():
            i,seed,op,ok,w,h=line.split()
            assert ok=='OK' and seed not in vals
            vals[seed]=(int(i),w,h)
    assert len(vals)==24
    return vals

if __name__=='__main__':
    main=logs(['pilot','main'])
    assert main==logs(['replay'])
    cohort=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
    rows=list(csv.DictReader((ROOT/'results/systems.csv').open()))
    paired=list(csv.DictReader((ROOT/'results/value_systems.csv').open()))
    assert len(cohort)==len(rows)==len(paired)==24
    for i,r in enumerate(cohort):
        seed=r['seed']
        path=ROOT/f'artifacts/trial_{seed}.zip'
        meta,d=unpack(path)
        vmeta,v=unpack(ROOT/f'results/value_{seed}.zip')
        assert all(str(meta[k])==str(vmeta[k])==x for k,x in r.items())
        assert (i,meta['weights'],sha(path))==main[seed]
        assert vmeta['source']==sha(path) and vmeta['weights']==meta['weights']
        assert seed==rows[i]['seed']==paired[i]['seed']
        check_train(d,meta)
        check_panel(d,rows[i])
        check_twins(d,v,paired[i])
    print('24 training logs, weights, exact replay and 48 archive checks OK')
    print('All fixed and adaptive bounds, decisions, replies and paired values OK')
