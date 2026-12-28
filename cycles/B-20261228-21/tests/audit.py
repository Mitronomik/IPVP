"""Independent audit of raw observations, neural scores and outcomes. No project imports."""
from pathlib import Path
import numpy as np
import csv, io, json, zipfile, hashlib


def rows(file):
    with open(file) as f:
        return list(csv.DictReader(f))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def close(x,y):
    np.testing.assert_allclose(x,y,atol=2.e-10,rtol=0)

def load(p):
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        return json.loads(z.read('metadata.json')), {k[:-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False)
            for k in z.namelist() if k.endswith('.npy')}

def part(a,tag):
    return {k[len(tag)+1:]:v for k,v in a.items() if k.startswith(tag+'_')}

def check_logs():
    for stage,tags in [('run',['pilot','main','replay']),('more',['more','more_replay'])]:
        for tag in tags:
            lines=Path('audit/'+tag+'.log').read_text().splitlines()
            assert sorted(int(x.split()[0]) for x in lines)==[i for i,r in enumerate(cohort)
                if tag not in ('main','pilot') or tag==r['group']]
            for line in lines:
                i,s,mode,ok,p,c=line.split()
                assert s==cohort[int(i)]['seed'] and ok=='OK' and mode==('verify' if 'replay' in tag else 'fit')
                assert p==sha('artifacts/run_'+s+'.zip' if stage=='more' else '../B-20261228-20/audit/cohort.csv')
                assert c==sha('artifacts/'+stage+'_'+s+'.zip')
    old=Path('audit/first')
    for f in old.glob('run_*.zip'):
        assert f.read_bytes()==(Path('artifacts')/f.name).read_bytes()
        assert sha(f) in (old/'pilot.log').read_text()
    assert len(list(old.glob('run_*.zip')))==6
    print('All run, replay and first pilot digests OK')

def dense(a,x):
    return np.einsum('...i,i->...',np.tanh(np.einsum('...i,ij->...j',x,a['w'])+a['b']),a['v'])+a['a'][0]

def pulse(p,x):
    # Reconstruct the four possible pulse encodings and pool their empirical frequencies.
    symbols=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    enc=np.tanh(symbols@p['u']+p['c'])
    index=2*x[...,0].astype(int)+x[...,1]
    freq=np.stack([(index==i).mean(-1) for i in range(4)],-1)
    return 1/(1+np.exp(-dense(p,freq@enc)))

def vote(pred,coin):
    return np.where(pred==0,coin[:,None],pred>0)

def choice(p,v,lotto):
    expected=dense(v,2*np.sort(p,2)-1)
    winners=expected>=expected.max(1,keepdims=True)-1.e-12
    return (winners*lotto).argmax(1),expected

def reader(p,w,act,reading,coin):
    r=np.arange(len(act))
    weights=dense(w,2*p[r,act,:,None]-1)
    signs=2.*reading[r,act]-1
    margin=np.sum(signs*weights[:,None,:],axis=2)
    # Independent einsum can move a machine-zero across a tie. Recheck with
    # the archived matrix multiplication order and count affected votes.
    exact=np.tanh((2*p[r,act,:,None]-1)@w['w']+w['b'])@w['v']+w['a'][0]
    restored=(signs*exact[:,None,:]).sum(2)
    close(margin,restored)
    changed=vote(margin,coin)!=vote(restored,coin)
    assert np.all(np.abs(margin[changed])<1.e-12)
    if changed.any():
        print('Arithmetic tie',seed,'differences',int(changed.sum()),'of',changed.size)
    return vote(restored,coin)

def data(a,tag,j):
    d=part(a,tag)
    if j is not None:
        for k in ('answer','ports','utility','critic','p','alt_ports','alt_answer'):
            if k in d:
                d[k]=d[k][j]
    return d

def check_panel(d,net,num):
    line=d['line']
    real=line>=0
    assert (real.sum(1)==5).all()
    assert np.all(d['truth'][:,0]!=d['truth'][:,1])
    assert np.all((d['passive']==d['truth'][:,0,None])|~real)
    links=(line[:,None,:]==np.arange(5)[None,:,None])
    assert np.array_equal(d['reading'][:,:5,0]^d['reading'][:,:5,1],links)
    assert np.array_equal(d['reading'][:,5,0],d['reading'][:,5,1])
    p=pulse(part(net,'effect'),d['tape'][...,:num,:])
    close(p,d['p'])
    button,value=choice(p,part(net,'choice'),d['lottery'])
    close(value,d['utility'])
    assert np.array_equal(button,d['ports'][0])
    guess=reader(d['p'],part(net,'reader'),button,d['reading'],d['coin'])
    assert np.array_equal(guess,d['answer'][0])
    assert np.array_equal(d['answer'][0],d['answer'][9])
    assert np.array_equal(d['ports'][0],d['ports'][9])
    assert np.all(d['answer'][1,:,0]==d['answer'][1,:,1])
    assert np.all(d['answer'][13,:,0]==d['answer'][13,:,1])
    assert np.array_equal(d['answer'][0],d['answer'][14])

def detect(d,exclude=False):
    found=[]
    truth=[]
    for wires,est in zip(d['line'],d['p']):
        obs=set()
        actual=set()
        for k in range(5):
            sensors=tuple(np.flatnonzero((est[k]>.7)&((wires>=0) if exclude else True)))
            correct=tuple(np.flatnonzero(wires==k))
            if len(sensors)>1:
                obs.add((k,sensors))
            if len(correct)>1:
                actual.add((k,correct))
        found.append(obs)
        truth.append(actual)
    return np.mean([a==b for a,b in zip(found,truth)]),np.mean([bool(a) for a in found])

def check_grade(d,n,avg,key,idx):
    exact,_=detect(d)
    _,false=detect(n)
    future=d['tape'][...,-1,0]!=d['tape'][...,-1,1]
    brier=1-np.mean((d['p']-future)**2)/np.mean((avg-future)**2)
    hit=lambda act:np.mean((d['line']==act[:,None]).sum(1)==3)
    use=hit(d['ports'][0])
    gap=use-hit(d['ports'][8])
    pred=d['answer']==d['truth'][None]
    acc=pred.mean((1,2))
    rescue=pred[0,:,1].mean()
    assert acc[1]==acc[13]==.5
    criteria=[exact>=.75,false<=.2,brier>=.25,use>=.8,gap>=.4,acc[0]>=.8,
              rescue>=.75,acc[0]-acc[1]>=.25,acc[0]-acc[2]>=.10,acc[0]-acc[3]>=.04]
    for k,v in dict(group_exact=exact,false_alarm=false,brier_gain=brier,right_action=use,
                    shift_gap=gap,accuracy=acc[0],rescue=rescue,over_sham=acc[0]-acc[1],
                    over_random=acc[0]-acc[2],over_single=acc[0]-acc[3],over_rule=acc[0]-acc[7]).items():
        close(float(scores[idx][key][k]),v)
    f=flags[idx][key]
    assert [int(f[t]) for t in ('cause','intervention','truth','all_pass')]==[
        all(criteria[:3]),all(criteria[3:5]),all(criteria[5:]),all(criteria)]
    if idx:
        diag=diagnostics[key]
        close(float(diag['exact_masked']),detect(d,True)[0])
        close(float(diag['false_masked']),detect(n,True)[1])
        close(float(diag['null_accuracy']),(d['alt_answer']==d['truth']).mean())
        close(float(diag['null_choice']),hit(d['alt_ports']))

cohort=rows('audit/cohort.csv')
assert len(cohort)==len({r['seed'] for r in cohort})==24
check_logs()
def index(file):
    return {(r['seed'],int(r.get('pairs',0))):r for r in rows('results/'+file+'.csv')}
scores=[index('scores'),index('repeat_scores')]
flags=[index('flags'),index('repeat_flags')]
diagnostics=index('repeat_mask_and_null')
for info in cohort:
    seed=info['seed']
    meta,a=load('artifacts/run_'+seed+'.zip')
    z,b=load('artifacts/more_'+seed+'.zip')
    assert str(meta['seed'])==seed==str(z['seed'])
    for j in (1,2,3):
        prefix='stage'+str(j)
        fields=set(part(a,prefix))
        assert fields==({'pairs'} if j==1 else {'pairs','reading','later'})
        if j>1:
            assert np.array_equal(np.sort(b[prefix+'_order']),np.arange(32768))
    y=a['stage1_pairs'][:,:,-1]
    avg=np.mean(y[:,:,0]!=y[:,:,1])
    close(avg,a['average'][0])
    assert np.array_equal(a['common_tape'][...,0],a['separate_tape'][...,0])
    for name in ['common','separate','two','four']:
        check_panel(part(a,name),a,6)
    check_grade(part(a,'common'),part(a,'separate'),avg,(seed,0),0)
    assert np.array_equal(b['common_tape'][...,0],b['separate_tape'][...,0])
    for j,num in enumerate([6,12,24,48]):
        d,n=data(b,'common',j),data(b,'separate',j)
        for t in (d,n):
            check_panel(t,a,num)
        c,_=choice(d['p'],part(b,'choice'),d['lottery'])
        assert np.array_equal(c,d['alt_ports'])
        ans=reader(d['p'],part(b,'reader'),c,d['reading'],d['coin'])
        assert np.array_equal(ans,d['alt_answer'])
        check_grade(d,n,avg,(seed,num),1)
    print(seed,'PASS primary, transfer, 21R, 21N',flush=True)
print('All 24 systems passed independent audit')
