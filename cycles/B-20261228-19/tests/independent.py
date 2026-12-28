"""Audit without importing code from this or prior cycles. Run inside the 19 directory."""
from pathlib import Path
import csv, io, json, zipfile, hashlib
import numpy as np

def load(file):
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None
        return (json.loads(z.read('metadata.json')),
                {k[:-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False)
                 for k in z.namelist() if k.endswith('.npy')})

def rows(file):
    with open(file) as f:
        return list(csv.DictReader(f))

def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def close(x,y,tol=1.e-7):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol)

def audit_fit(a):
    assert np.array_equal(a['centres'][-1],a['weights'])
    assert np.array_equal(a['candidates'][:,0],a['centres'][:-1])
    for j,(pop,loss) in enumerate(zip(a['candidates'],a['train_mse'])):
        winners=sorted(range(len(loss)),key=lambda i:loss[i])[:9]
        close(a['centres'][j+1],(a['centres'][j]+3*pop[winners].mean(0))/4,1e-12)

def audit_memory(a,weights):
    # Reconstruct the filter directly from bits using a different axis order.
    old=a['pre']
    x=a['reports']
    for j,length in [(1,1),(2,2),(4,32),(6,8),(7,32)]:
        assert np.array_equal(x[j,:length],~x[0,:length])
        assert np.array_equal(x[j,length:],x[0,length:])
    close(a['truth'][4],1-a['truth'][7])
    for k in ['prediction','gate','old_mass']:
        v=a[k]
        assert np.array_equal(v[2,:2],v[4,:2]) and np.array_equal(v[4],v[7])
        assert np.array_equal(v[6,:8],v[4,:8])
    s=np.zeros((8,96,2))
    n=s.copy()
    f=s+.5
    for i in range(80):
        b=old[i] if i<48 else x[:,i-48]
        q=(s+.5)/(1+n)
        inp=np.vstack([u.ravel() for u in (abs(q-b),abs(f-b),abs(q-f),n/(8+n),abs(q-.5))])
        h=np.tanh(weights[:20].reshape(5,4).T@inp + weights[20:24,None])
        v=weights[24:28]@h+weights[28:33]@inp+weights[33]
        g=(1/(1+np.exp(-v))).reshape(n.shape)
        s,n,f=s*g+b,n*g+1,f+.35*(b-f)
        if i==47:
            count=n.copy()
            close([s[0],n[0],f[0]],a['state'])
        if i>=48:
            count*=g
            close(a['gate'][:,i-48],g)
            close(a['old_mass'][:,i-48],count/n)
            close(a['prediction'][:,i-48],(s+.5)/(n+1))
    # Swap the two retention schedules and retain the actual evidence.
    u,z=a['state'][:2]
    for k in range(32):
        gg=a['gate'][[4,0],k].astype(float)
        u,z=u*gg+x[[0,4],k],z*gg+1
        close((u+.5)/(z+1),a['swapped'][:,k],1.e-6)
    return ((a['prediction']-a['truth'][:,:,None,:])**2).mean((1,2,3))

def audit_active(a):
    act=a['actions']
    assert np.all((act<4).sum(-1)<=24)
    assert np.all((act<4)==(act[0,0,0]<4))
    assert np.all(act[0,...,:48]==act[1,...,:48])
    assert np.all(a['events'][0,:48]==a['events'][1,:48])
    assert np.all((a['events'][0]^a['events'][1])<=np.isin(a['rank'],[0,3]))
    assert np.all(np.sort(a['rank'],axis=1)==np.arange(4))
    stale=np.zeros((*act.shape[:-1],4),bool)
    residual=[]
    for t in range(96):
        stale |= a['events'][:,None,t]
        chosen=act[...,t,None]==np.arange(4)
        assert np.array_equal((stale & chosen).any(-1),a['found'][...,t])
        stale[chosen]=False
        residual.append(stale.sum(-1))
    assert np.array_equal(np.stack(residual,-1),a['losses'])
    return np.mean(residual[48:],axis=(0,3))/4

def audit_score(a,weights,row):
    mse=audit_memory(a,weights)
    close(a['mse'][0].mean(-1),mse,1.e-11)
    signs=np.array([-1,1])
    b=(a['prediction'][:,11]-.5)*signs
    joint=np.mean((b[2]>0)&(b[4]<0))
    m=a['old_mass'][:,11].astype(float).mean((1,2))
    swap=((a['swapped']-a['truth'][[0,4],:,None,:])**2).mean()
    margin=swap-mse[[0,4]].mean()
    for j,g in [(1,1.),(5,.8)]:
        s=a['pre'].astype(float)
        p0=(g**np.arange(47,-1,-1))
        total=(s*p0[:,None,None]).sum(0)
        n=p0.sum()
        for k in range(32):
            total=g*total+a['reports'][:,k]
            n=n*g+1
            q=((total+.5)/(n+1)).astype('f4')
            close(((q-a['truth'][:,k,None,:])**2).mean((1,2)),a['mse'][j,:,k],1.e-7)
    passed=(joint>=.8 and m[4]<=.1 and m[0]>=.3 and
            mse[4]<=.75*a['mse'][1,4].mean() and
            mse[0]<a['mse'][5,0].mean() and margin>0)
    loss=audit_active(a)
    cost=loss[0,1]-loss[0,0]
    benefit=loss[1,0]-loss[1,1]
    check=dict(pair12=joint,mass_step=m[4],mass_stable=m[0],mass_two=m[2],
               exchange_loss=margin,passed=int(passed),benefit=benefit,cost=cost,
               transfer=int(benefit>=.01 and cost<=.005))
    for k,v in check.items():
        close(float(row[k]),v,1.e-10)

cohort=rows('audit/cohort.csv')
assert len(cohort)==len(set(r['seed'] for r in cohort))==24
tables={s:rows('results/'+s+'/scores.csv') for s in ['19','19R','19X']}
for i,info in enumerate(cohort):
    file=Path('artifacts')/('run_'+info['seed']+'.zip')
    m,a=load(file)
    r,b=load(file.with_name('rare_'+info['seed']+'.zip'))
    parent=Path('../B-20261228-18/artifacts')/('split_'+info['parent']+'.zip')
    assert m['parent_sha256']==r['parent_sha256']==sha(parent)
    with zipfile.ZipFile(parent) as z:
        par=np.load(io.BytesIO(z.read('policy.npy')),allow_pickle=False)
    assert np.array_equal(par,a['policy']) and np.array_equal(par,b['policy'])
    assert r['primary_sha256']==sha(file)
    assert m['testing']!=r['testing'] and not np.array_equal(a['pre'],b['pre'])
    assert np.array_equal(a['centres'][0],b['centres'][0])
    audit_fit(a)
    audit_fit(b)
    x=b.copy()
    for k in list(x):
        if k.startswith('x_'):
            x[k[2:]]=x[k] if k!='x_mse' else np.concatenate([x[k],b['mse'][1:]])
    assert np.array_equal(b['actions'][:,[0,2]],x['actions'][:,[0,2]])
    for tag,data,weights in [('19',a,a['weights']),('19R',b,b['weights']),('19X',x,a['weights'])]:
        row=tables[tag][i]
        assert row['seed']==info['seed']==str(m['seed'])==str(r['seed'])
        audit_score(data,weights,row)
    print(info['seed'],'19 19R 19X PASS',flush=True)
print('OK 48 fits, 72 evaluations, all panels')
