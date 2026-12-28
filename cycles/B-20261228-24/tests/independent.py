"""Verification with NumPy only. Reconstruct physical signals, revisions, choices and controls."""
import csv,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def unpack(p):
    with zipfile.ZipFile(p) as z:
        assert not z.testzip()
        return json.loads(z.read('metadata.json')),{k[:-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False)
            for k in z.namelist() if k.endswith('.npy')}

def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2.e-10)

def subset(d,tag):
    return {k[len(tag)+1:]:v for k,v in d.items() if k.startswith(tag+'_')}

def slope(d):
    good=d['base_good'].astype(float)
    obs=np.r_[good,5-good]*2-5
    label=np.repeat([1.,0.],len(good))
    w=0.
    for _ in range(240):
        w+=.45*np.mean((label-1/(1+np.exp(-w*obs)))*obs)
    equal(d['base_w'],[w,0,0,0,0])
    return w

def reconstruct(d,tag,w,training=False,weak=False):
    key=subset(d,tag)
    raw,counts,law=key['raw'],key['counts'],key['law']
    if training:
        mode=key['mode']
        ind=np.arange(len(raw))
    else:
        mode=np.tile(np.arange(4),len(raw))
        ind=np.repeat(np.arange(len(raw)),4)
        if weak:
            mode=np.r_[mode,np.full(len(raw),4)]
            ind=np.r_[ind,np.arange(len(raw))]
    raw=raw[ind]
    counts=counts[ind]
    law=law[ind]
    t,f,h,u,v,coin=[(raw//(2**i))%2 for i in range(6)]
    z=u+2*v
    one=np.ones_like(t)
    rules=[u,v,u!=v,one-u,one-v,u==v]
    target=np.choose(law[:,None],rules)
    truth=np.where(mode[:,None]==2,target,np.where(mode[:,None]==3,h,t))
    if weak:
        truth[mode==4]^=d['noise']
    main=np.where(mode[:,None]==1,f,t)
    count1,count2=counts%8,counts//8
    assert count1.max()<=5 and count2.max()<=5
    sig1=(count1*2.-5.)*(main*2.-1.)
    sig2=(count2*2.-5.)*(t*2.-1.)
    hot=(z[:,:16,None]==np.arange(4))
    assert np.all(hot.sum(1)==4)
    bias=np.zeros((len(z),4))
    for _ in range(20):
        grad=(truth[:,:16,None]-1./(1.+np.exp(-bias[:,None,:])))*hot
        bias+=.2*grad.sum(1)
    scores=np.stack([sig1*w,sig2*w,np.take_along_axis(bias,z,axis=1)],2)[:,16:]
    signs=np.where(scores==0,coin[:,16:,None],scores>0)
    y=truth[:,16:]
    records=np.concatenate([np.tanh(.5*scores),y[:,:,None]*2.-1.],2)
    return mode,bias,records,signs,y

def forward(m,x):
    return np.tanh(x@m['w']+m['b'])@m['v']+m['a'][0:3]

def encoding(m,x):
    return np.tanh(x@m['u']+m['c']).mean(1)

def decide(q,cost=(.15,.15,.15)):
    row=q-np.array(cost)
    return np.where(row.max(1)>=0,row.argmax(1),3)

def paid(d,tag,w,source=None):
    mode,bias,rec,p,y=reconstruct(d,tag,w,True)
    sel=subset(d,tag)
    result=p[np.arange(len(y)),-1,sel['action']]
    equal(np.where(result==y[:,-1],1,-1),sel['gross' if source is not None else 'return_gross'])
    if source is None:
        equal(result,sel['choice'])
    else:
        equal(forward(source,encoding(source,rec[:,:32])),sel['predictions'])

def main(d,w,row):
    m=subset(d,'model')
    paid(d,'train',w)
    k,_,rec,_,_=reconstruct(d,'cal',w)
    cal=encoding(m,rec)
    centers=cal.reshape(-1,4,16).mean(0)
    equal(centers,d['centers'])
    mode,bias,rec,p,y=reconstruct(d,'panel',w)
    equal(mode,d['mode'])
    equal(bias,d['bias'])
    equal(p[:,48:],d['answer'])
    equal(y[:,48:],d['truth'])
    equal(np.where(p[:,48:]==y[:,48:,None],1.,-1.).mean(1),d['gross'])
    x=rec[:,:48]
    h=encoding(m,x)
    equal(h,d['hidden'])
    q=forward(m,h)
    equal(q,d['values'])
    action=decide(q)
    equal(action,d['active'])
    equal(action,d['alias'])
    equal(1-y[3::4,48:],d['twin_truth'])
    equal(action[3::4],d['twin_action'])
    equal(decide(q,(.75,.15,.15)),d['costly'])
    order=np.arange(len(mode)).reshape(-1,4)[:,[1,0,2,3]].ravel()
    equal(action[order],d['swap'])
    equal(action[::4],d['repaired'])
    equal(np.linalg.norm(h[:,None]-centers,axis=2).argmin(1),d['readout'])
    equal(decide(np.where(p[:,:48]==y[:,:48,None],1.,-1.).mean(1)),d['empirical'])
    for j,n in enumerate([4,8,16,32]):
        equal(decide(forward(m,encoding(m,x[:,:n]))),d['short'][j])
    shuffled=x.copy()
    shuffled[:,:,3]=x[np.arange(len(x))[:,None],d['permutation'],3]
    hh=encoding(m,shuffled)
    equal(decide(forward(m,hh)),d['shuffle'])
    equal(np.linalg.norm(hh[:,None]-centers,axis=2).argmin(1),d['shuffle_readout'])
    rev=rec[::4].copy()
    rev[:,:,0]*=-1.
    invq=forward(m,encoding(m,rev[:,:48]))
    equal(invq,d['inverted_values'])
    equal(decide(invq),d['inverted'])
    expected=p[::4,48:].copy()
    expected[:,:,0]=1-expected[:,:,0]
    equal(expected,d['inverted_answer'])
    equal((action==mode).mean(),float(row['active_match']))
    equal((action[3::4]==3).mean(),float(row['active_U_match']))
    equal((d['readout']==mode).mean(),float(row['readout_match']))
    net=np.concatenate([d['gross']-.15,np.zeros((len(mode),1))],axis=1)
    value=net[np.arange(len(mode)),action].mean()
    equal(value,float(row['active_pay']))
    equal(value-net.mean(0).max(),float(row['fixed_advantage']))
    assert np.all(d['panel_law']%3==2) and np.all(d['train_law']%3!=2)
    equal((d['panel_raw'][:,16+48:]>>5).repeat(4,axis=0),d['prior'])

def adjusted(d,w,m,row):
    paid(d,'training',w,m)
    mode,bias,rec,p,y=reconstruct(d,'panel',w,weak=True)
    equal(d['mode'],mode)
    equal(d['bias'],bias)
    equal(p[:,192:],d['answer'])
    equal(y[:,192:],d['truth'])
    for n in [48,192]:
        q=forward(m,encoding(m,rec[:,:n]))
        emp=np.where(p[:,:n]==y[:,:n,None],1.,-1.).mean(1)
        for tag,v in [('original',q),('adjusted',forward(subset(d,'cal'),q)),('empirical',emp)]:
            k=tag+'_'+str(n)+'_'
            equal(v,d[k+'q'])
            a=decide(v)
            equal(d[k+'action'],a)
            equal((a[mode==3]==3).mean(),float(row[k+'U']))
            equal((a[mode<4]==mode[mode<4]).mean(),float(row[k+'match']))
            equal((a[mode==4]==3).mean(),float(row[k+'W_stop']))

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
    cohort=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
    assert len(cohort)==24
    for series,prefix in [('run',''),('adjust','r_')]:
        reg=logs([prefix+'pilot',prefix+'main'])
        assert reg==logs([prefix+'replay'])
        rows=list(csv.DictReader((ROOT/'results'/('systems.csv' if not prefix else 'adjust_systems.csv')).open()))
        assert len(rows)==len(cohort)
        for i,r in enumerate(cohort):
            seed=r['seed']
            path=ROOT/f'artifacts/{series}_{seed}.zip'
            meta,d=unpack(path)
            assert all(str(meta[k])==x for k,x in r.items())
            assert (i,meta['weights'],sha(path))==reg[seed]
            assert seed==rows[i]['seed']
            if prefix:
                parent=ROOT/f'artifacts/run_{seed}.zip'
                assert meta['source']==sha(parent)
                _,base=unpack(parent)
                adjusted(d,base['base_w'][0],subset(base,'model'),rows[i])
                weights=subset(d,'cal')
                checksum=hashlib.sha256()
            else:
                main(d,slope(d),rows[i])
                weights=subset(d,'model')
                checksum=hashlib.sha256(d['base_w'].tobytes())
            for key in sorted(weights):
                checksum.update(weights[key].tobytes())
            assert checksum.hexdigest()==meta['weights']
        print(series,'24 archive checks, replays, physical signals, updates, interventions and decisions OK',flush=True)
