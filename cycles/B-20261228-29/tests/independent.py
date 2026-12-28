"""Recompute the admission decision from archived arrays, without experiment imports."""
from pathlib import Path
import csv,io,json,zipfile
import numpy as np
root=Path(__file__).resolve().parents[1]
with (root/'results/systems.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(set(r['seed'] for r in rows))==24
for r in rows:
    with zipfile.ZipFile(root/'artifacts'/('encode_'+r['seed']+'.zip')) as z:
        m=json.loads(z.read('metadata.json'))
        data={s[:-4]:np.load(io.BytesIO(z.read(s)),allow_pickle=False)
              for s in z.namelist() if s.endswith('.npy')}
    key=m['key']
    assert int(r['ref'])==key
    with zipfile.ZipFile(root.parent/'B-20261228-28/artifacts'/('revise_'+r['parent']+'.zip')) as z:
        for a,b in [('W','w'),('b','b')]:
            old=np.load(io.BytesIO(z.read('live_state_'+b+'.npy')),allow_pickle=False)
            np.testing.assert_array_equal(old[-1],data['trace_'+a][0][:len(old[-1])])
    bit=((data['state']+data['action']==2)^data['flip'].astype(bool)).astype(int)
    np.testing.assert_array_equal(bit,data['bit'])
    assert (data['polarity'][:96]==1).all()
    np.testing.assert_array_equal(np.sort(bit[96:]),np.sort(data['shuffled']))
    g=np.zeros((417,3))
    for j in range(416):
        for k in range(3):
            use=data['arm'][j]==k
            g[j+1,k]=g[j,k]
            if use.any():
                net=np.mean(bit[j,use])-(.07 if k else 0)
                g[j+1,k]+=.1*(net-g[j,k])
    np.testing.assert_allclose(g,data['gate'],atol=2e-15,rtol=0)
    start,chosen=g[96].argmax(),g[-1].argmax()
    assert start==int(r['start']) and chosen==int(r['chosen'])
    x=data['test']
    assert x.shape==(3,3,256,3,2,6)
    assert np.array_equal(x[0,:,:,0],x[0,:,:,2,::-1])
    assert np.all(x[0,...,2:]==0) and np.all(x[...,:2]==x[0,...,:2])
    for arm in [1,2]:
        assert (x[arm,...,3+arm]==1).all() and (x[arm,...,6-arm]==0).all()
    assert np.all(np.sign(x[key,...,3]-x[key,...,2])==[1,-1])
    assert np.all(np.sign(x[3-key,...,3]-x[3-key,...,2])==
                  data['order'][None,:,:,None]*np.array([1,-1]))
    delta=np.diff(data['levels'],axis=-1).squeeze(-1)
    true=np.where(abs(delta)<.1,0,np.sign(delta))
    assert np.all(true==[-1,0,1])
    assert np.all(np.sign(np.diff(x[key,:,:,::2,:,:2],axis=-1)[...,0])==
                  true[None,:,::2,None]*np.array([1,-1]))
    target=-true[None,:,:,None]

    def network(arm,source):
        def p(k):
            if source in ('head','shuffle'): return data[source+'_'+k]
            i=12 if source=='warm' or (source=='rollback' and k not in ('U','e')) else -1
            return data['trace_'+k][i]
        inp=x[arm].reshape(-1,6)
        hidden=np.tanh(np.dot(inp,p('W'))+p('b'))
        z=np.tanh(np.dot(hidden,p('V'))+p('c'))
        a=np.argmax(np.dot(z,p('U'))+p('e'),axis=1).reshape(3,256,3,2)-1
        return z.reshape(3,256,3,2,4),a

    def check(field,value):
        assert abs(float(r[field])-value)<1e-9,(r['seed'],field,value,r[field])

    def ratio(phase):
        z,a=network(key,phase)
        np.testing.assert_allclose(z,data[phase+'_z'],atol=2e-14)
        np.testing.assert_array_equal(a+1,data[phase+'_action'])
        values=[]
        for scale in z[1:]:
            norm=lambda x:np.sqrt((x*x).sum(axis=-1)).mean()
            values.append(norm(np.diff(scale[:,::2],axis=2))/norm(scale[:,2]-scale[:,0]))
        check(phase+'_z_R',np.mean(values))
        return np.mean(values)
    old,new=ratio('warm'),ratio('final')
    before=(network(start,'warm')[1][0,:,:,0]==-true).mean()
    a=network(chosen,'final')[1]
    good=a==target
    after=good[0,:,:,0].mean()
    check('old_linear',before)
    check('new_linear',after)
    behavior=before>=.90 and chosen==key and before-after<=.05
    for i in [1,2]:
        behavior &= (good[i].mean()>=.9 and (a[i,:,:,0]==a[i,:,:,1]).mean()>=.95
                     and good[i,:,::2].all(axis=1).mean()>=.85 and good[i,:,1].mean()>=.90)
    pairs=(good[1:,:,0]==True)&good[1:,:,2,::-1]
    check('avg_collision',pairs.mean())
    off=network(0,'final')[1]==target
    assert not (off[1:,:,0]&off[1:,:,2,::-1]).any()
    controls=True
    for name,threshold in [('rollback',.2),('head',.15),('shuffle',.25)]:
        gain=float((network(key,'final')[1]==target)[1:].mean()-(network(key,name)[1]==target)[1:].mean())
        check('gain_'+name,gain)
        controls &= gain>=threshold
    checks=[behavior,pairs.mean()>=.85,new<=.35 and new<=old/2,controls]
    for k,v in zip(['behavior','collision','geometry','control'],checks): check(k+'_pass',int(v))
    check('pass',int(all(checks)))
    print(r['seed'],*[int(v) for v in checks],int(all(checks)),'OK')
