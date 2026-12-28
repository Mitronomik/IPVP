"""Recompute cohort endpoints, joint supports, sensor paths and invariants without importing project code."""
from pathlib import Path
import numpy as np
import csv, io, json, zipfile, hashlib

def rows(filename):
    with open(filename) as f:
        return list(csv.DictReader(f))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(p):
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        return json.loads(z.read('metadata.json')), {k[:-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False)
            for k in z.namelist() if k.endswith('.npy')}

def prob(z):
    p=np.exp(z.astype(float)-z.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)

def close(x,y):
    np.testing.assert_allclose(x,y,atol=2.e-6,rtol=0)

def code(x):
    return x@np.array([1,2,4,8])

def score(z,ids):
    p=prob(z)
    v=p[np.arange(len(p))[:,None],ids]
    valid=np.array([set(r.argsort()[-2:])==set(t) for r,t in zip(p,ids)])
    return valid&(v.min(1)>=.2)&(v.sum(1)>=.75)

def part(a,tag):
    return {k[len(tag)+1:]:v for k,v in a.items() if k.startswith(tag+'_')}

def scan_logs():
    for stage,groups in [('run',['pilot','main','replay']),('stress',['stress','stress_replay'])]:
        for tag in groups:
            lines=Path('audit/'+tag+'.log').read_text().splitlines()
            subset=[i for i,r in enumerate(cohort) if tag not in ('main','pilot') or tag==r['group']]
            assert sorted(int(x.split()[0]) for x in lines)==subset
            for line in lines:
                i,s,op,status,parent,child=line.split()
                row=cohort[int(i)]
                assert s==row['seed'] and status=='OK' and op==('verify' if 'replay' in tag else 'fit')
                assert child==sha('artifacts/'+stage+'_'+s+'.zip')
                src='../B-20261228-19/artifacts/rare_'+row['parent']+'.zip' if stage=='run' else 'artifacts/run_'+s+'.zip'
                assert parent==sha(src)

def old_observations(data,weight):
    n=len(data['a'])
    s=np.zeros((n,4))
    mass=s.copy()
    fast=s+.5
    for t,b in enumerate(data['tape'].swapaxes(0,1)):
        m=(s+.5)/(mass+1)
        features=np.stack([abs(m-b),abs(fast-b),abs(fast-m),1-8/(mass+8),abs(.5-m)],-1)
        h=np.tanh(features@weight[:20].reshape(5,4)+weight[20:24])
        keep=1/(1+np.exp(-h@weight[24:28]-features@weight[28:33]-weight[-1]))
        s=s*keep+b
        mass=mass*keep+1
        fast+=.35*(b-fast)
        if t in [47,71]:
            close(2*(s+.5)/(mass+1)-1,data['snap'][:,int(t==71)])

def decode(p,d):
    # Independent, step-by-step reconstruction of the GRU and the output distribution.
    x=np.concatenate([d['snap'],d['distract']*2.-1],1)
    h=np.zeros((len(x),32))
    out=[]
    for j in range(18):
        before=np.column_stack([x[:,j],np.full(len(x),float(j<2))])
        gates=np.column_stack([before,h])@p['mem_g']+p['mem_bg']
        z,r=np.split(1/(1+np.exp(-gates)),2,axis=1)
        candidate=np.tanh(np.column_stack([before,h*r])@p['mem_c']+p['mem_bc'])
        h=h*(1-z)+candidate*z
        if j>=1:
            out.append(h@p['mem_out']+p['mem_bias'])
        if j==5:
            close(h,d['state'])
    return np.array(out)

def check_one(i,r):
    seed=r['seed']
    file='artifacts/run_'+seed+'.zip'
    m,a=load(file)
    meta,e=load('artifacts/stress_'+seed+'.zip')
    assert m['seed']==meta['seed']==int(seed) and meta['parent_sha256']==sha(file)
    prior='../B-20261228-19/artifacts/rare_'+r['parent']+'.zip'
    assert sha(prior)==m['parent_sha256']
    with zipfile.ZipFile(prior) as z:
        assert np.array_equal(a['parent_weights'],np.load(io.BytesIO(z.read('weights.npy')),allow_pickle=False))
    assert set((a['train_a']!=a['train_b']).sum(1))=={0,1,2,4}
    assert ((a['train_y']==code(a['train_a']))|(a['train_y']==code(a['train_b']))).all()
    ix=np.arange(192)
    for name,num in [('main',2),('stable',0),('transfer',3)]:
        d=part(a,name)
        assert np.all((d['a']!=d['b']).sum(1)==num)
        assert np.all((d['cal_y']!=d['cal_screen']).sum(1)==6)
        assert np.all(np.sort(d['cal_role'],axis=1)==np.arange(4))
        delta=d['responses'][:,0]!=d['responses'][:,1]
        assert np.array_equal(delta,(d['a']!=d['b'])[:,:,None]&(d['cal_role']==0)[:,None,:])
        assert d['choices'].min()>=0 and d['choices'].max()<=16
        assert np.all(d['posterior'][[1,6,8],:,0]==d['posterior'][[1,6,8],:,1])
        old_observations(d,a['parent_weights'])
        curve=decode(a,d)
        close(curve[4],d['logits'])
        if name=='main':
            close(curve,e['delay'])
    d=part(a,'main')
    assert np.array_equal((d['a']+d['b'])[:96],(d['a']+d['b'])[96:])
    ids=np.column_stack([code(d['a']),code(d['b'])])
    assert np.all(np.sort(ids[:96],1)!=np.sort(ids[96:],1))
    pick=d['choices'][0]
    # Decisions use double precision. Archived float32 gains can tie after rounding.
    states=np.array([[int(k) for k in format(j,'04b')[::-1]] for j in range(16)])
    marg=prob(decode(a,d)[4])@states
    signals=np.stack([2.*(d['cal_reply']==d[k][:,None]).mean(-1)-1 for k in ['cal_y','cal_screen']],-1)
    inp=np.empty((192,4,4,3))
    inp[...,0]=2*marg[:,:,None]-1
    inp[...,1:]=signals[:,None]
    gains=(np.tanh(inp.reshape(-1,3)@a['q_w']+a['q_b'])@a['q_v']+a['q_a']).reshape(192,16)
    close(gains,d['gain'].reshape(192,16))
    reconstructed=np.where(gains.max(1)>.2,gains.argmax(1),16)
    assert np.array_equal(pick,reconstructed)
    low=d['gain'].reshape(192,16)
    rounded=np.where(low.max(1)>.2,low.argmax(1),16)
    if np.any(rounded!=pick):
        print(seed,'float32 choice differences',int(sum(rounded!=pick)),'float64 matched')
    assert np.array_equal(pick,d['choices'][9])
    assert np.array_equal(pick,d['choices'][7])
    valid=score(d['logits'],ids)
    erase=score(d['erased'],ids)
    probed=(pick<16)
    informative=[]
    other=[[],[]]
    lookup=np.array([[int(k) for k in format(j,'04b')[::-1]] for j in range(16)])
    post=prob(d['posterior'])
    for j,c in enumerate(pick):
        bit,button=divmod(int(c),4)
        discrep=set(np.flatnonzero(d['a'][j]!=d['b'][j]))
        informative.append(bit in discrep and d['cal_role'][j,button]==0)
        unseen=sorted(discrep-{bit})
        for l,step in enumerate((0,9)):
            guess=post[step,j]@lookup>.5
            other[l].append((guess[:,unseen]==lookup[ids[j]][:,unseen]).mean())
    other=np.mean(other,1)
    exact=(post.argmax(-1)==ids).mean((1,2))
    assert max(exact[1],exact[6],exact[8])<=.5
    def loss(k):
        return -np.log(post[k,ix[:,None],np.arange(2),ids]).mean()+.2*(d['choices'][k]<16).mean()
    gain=loss(8)-loss(0)
    scrambled=d['choices'][5]
    bad=((scrambled<16)&(d['cal_role'][ix,scrambled%4]==0)&
         (d['a']!=d['b'])[ix,scrambled%16//4]).mean()
    stable=(a['stable_choices'][0]<16).mean()
    hint,copy=(d['hint_choices']!=16).mean((1,2))
    basic=(probed.mean()>=.8 and stable<=.2 and copy-hint>=.4 and (d['no']<16).mean()<=.2)
    both=np.logical_and(*np.split(valid,2)).mean()
    memory=(valid.mean()>=.75 and both>=.60 and valid.mean()-erase.mean()>=.3 and other[0]-other[1]>=.2)
    final=(np.mean(informative)>=.75 and exact[0]>=.85 and exact[0]-exact[1]>=.25 and gain>0
           and np.mean(informative)-bad>=.30)
    for key,value in dict(two=valid.mean(),quartets=both,other=other[0],other_factor=other[1],
        accuracy=exact[0],repeat=exact[1],saving=gain,probe=np.mean(informative),
        buy_stable=stable,buy_hint=hint,buy_copy=copy,scrambled=bad).items():
        close(float(scores[seed][key]),value)
    for k,v in dict(need=basic,memory=memory,check=final,complete=basic and memory and final).items():
        assert int(flags[seed][k])==int(v)
    # Stress test retrieval and outcomes
    for step in range(17):
        record=delays[seed,step]
        close(score(e['delay'][step],ids).mean(),float(record['two']))
        close((e['after'][step].argmax(2)==ids).mean(),float(record['after']))
    for v,label in enumerate(meta['variants']):
        for j,policy in enumerate(meta['policies']):
            data=challenges[seed,label,policy]
            choices=e['selected'][v,:,j]
            on=(choices<16)&(choices%4==np.arange(4)[:,None])
            if label=='blind':
                assert np.all(choices==choices[0])
                close(on.mean(),.25*(choices<16).mean())
            useful=on&(d['a']!=d['b'])[ix,choices%16//4]
            close(useful.mean(),float(data['informative']))
            close((e['decision'][v,:,j]==ids).mean(),float(data['exact']))
    print(seed,'PASS',int(basic),int(memory),int(final),flush=True)

cohort=rows('audit/cohort.csv')
assert len(cohort)==len(set(r['seed'] for r in cohort))==24
scan_logs()
scores={r['seed']:r for r in rows('results/scores.csv')}
flags={r['seed']:r for r in rows('results/criteria.csv')}
delays={(r['seed'],int(r['steps'])):r for r in rows('results/delay.csv')}
challenges={(r['seed'],r['case'],r['rule']):r for r in rows('results/challenge.csv')}
for i,r in enumerate(cohort):
    check_one(i,r)
print('All 24 systems and 48 archives passed')
