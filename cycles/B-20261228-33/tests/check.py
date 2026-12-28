"""Recompute deployment decisions and scoring directly from the saved evidence, no training code imports."""
import csv,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
def read(p,prefix=''):
    with zipfile.ZipFile(p) as z:
        return json.loads(z.read('metadata.json')),{
            k[len(prefix):-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False)
            for k in z.namelist() if k.endswith('.npy') and k.startswith(prefix)}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def predict(d,k,a):
    v=lambda name:d[k+'_'+name]
    x=(a-v('mean'))/v('sd')
    return np.tanh(x@v('w')+v('b'))@v('v')+v('c')[0]>=0.
def close(a,b): np.testing.assert_allclose(a,b,rtol=0,atol=1.e-9)
eq=np.testing.assert_array_equal
def table(filename):
    with (root/'results'/filename).open() as f: return list(csv.DictReader(f))

def check(i,r,shift):
    seed=int(r['seed'])
    p=root/'artifacts'/f'trust_{seed}.zip'
    m,d=read(p)
    src=root.parent/'B-20261228-32/artifacts'/('design_'+r['parent']+'.zip')
    meta,orig=read(src,'exam_')
    assert m['parent_sha256']==sha(src)
    info,_=read(root.parent/'B-20261228-31/artifacts'/('errors_'+str(meta['parent'])+'.zip'),'gate_')
    _,judge=read(root.parent/'B-20261228-30/artifacts'/('world_'+str(info['parent'])+'.zip'),'select_')
    for k,v in judge.items(): eq(v,d['old_'+k])
    eq(np.sort(d['train_perm']),np.arange(4096))
    eq(d['first_w'][2:],0)
    _,practice=read(src,'practice_')
    assert (practice['mode'][d['train_id']]==0).all()
    ids=d['exam_id']
    eq(np.bincount(ids,minlength=40),32*(orig['mode']<2))
    eq(d['exam_kind'],orig['mode'][ids])
    gain=(orig['designed_value'][ids]-.5)*np.array([0,0,.12,.12,.06,.65])[:,None]
    close(gain,d['exam_gain'])
    obs=d['exam_counts']
    for a,b in [(0,3),(1,2)]: eq(obs[a,:,0],obs[b,:,0])
    for a,b in [(0,1),(2,3)]: eq(obs[a,:,1:],obs[b,:,1:])
    assert np.all((obs>=0)&(obs<=np.array([256,1536,1536,1024])[:,None]))
    data=(obs[:,:,:3]/np.array([256,1536,1536])[:,None]).reshape(6,512,6)
    b={k:predict(d,k,data) for k in ['new','early','shuffle','first']}
    b['old']=predict(d,'old',data[:,:,:2])
    pool=obs[:,:,:3].sum(2)/3328
    b['combined']=predict(d,'old',pool)
    b['all_cost']=np.diff(pool,axis=-1)[...,0]>.02
    b['late_cost']=np.diff(obs[:,:,1:3].sum(2),axis=-1)[...,0]/3072>.02
    for j,k in enumerate(m['methods']):
        eq(b[k],d['exam_score'][j]>=.5)
        for key,z in zip('NTWHDS',b[k]):
            close(z.mean(),float(r[k+'_'+key]))
        close((b[k][:4]*(gain[:4]-.02)).mean(),float(r[k+'_utility']))
        close((b[k][:4]*(np.diff(obs[:4,:,3],axis=-1)[...,0]/1024-.02)).mean(),float(r[k+'_realised']))
    n,t,w,h,near,s=b['new']
    fp=b['old'][:2]
    revoked=(fp&~b['new'][:2]).sum()
    assert int(r['revoked'])==revoked
    sh=b['shuffle']
    diff=(w.mean()-t.mean()-sh[2].mean()+sh[1].mean())/2
    pp=[max(n.mean(),t.mean())<=.1 and fp.any() and revoked>=.8*fp.sum(),
        min(h.mean(),w.mean())>=.75 and s.mean()>=.95 and min(w[d['exam_kind']==j].mean() for j in (0,1))>=.65,
        (w&~t).mean()>=.65 and diff>=.15,
        h.mean()-t.mean()>=.5 and b['early'][1].mean()-b['early'][3].mean()>=.15,
        ((b['new'][:4].astype(float)-b['old'][:4])*(gain[:4]-.02)).mean()>=.004]
    eq(pp,[int(r[k+'_pass']) for k in ('reject','detect','pair','reverse','benefit')])
    eq(int(all(pp)),int(r['pass']))
    idx=d['past_id']
    eq(orig['mode'][idx],3)
    eq(orig['rep'][idx],np.arange(8))
    eq(orig['adopt'][idx],d['past_old'])
    eq(d['past_counts'][:,:,0],np.broadcast_to(orig['designed_compare'][idx]*256,(128,8,2)))
    hist=predict(d,'new',(d['past_counts']/np.array([256,1536,1536])[:,None]).reshape(128,8,6))
    eq(hist,d['past_score']>=.5)
    eq(int(r['past_again']),(hist[1:]&d['past_old'].astype(bool)).sum())
    sm,sd=shift
    assert sm['sources'][i]==sha(p)
    cx=sd['counts'][i]
    eq(cx[2],obs[[0,2],:,:3])
    assert np.all(cx[0:2]<=cx[2]) and np.all(cx[3:]>=cx[2])
    x=(cx/np.array([256,1536,1536])[:,None]).reshape(5,2,512,6)
    eq(predict(d,'new',x),sd['score'][i]>=.5)
    for j in (0,1):
        a=x[2].copy()
        a[:,:,j::2]=.5
        eq(predict(d,'new',a),sd['masked'][i,j]>=.5)
    print(seed,int(all(pp)),int(fp.sum()),int(revoked),'OK')

if __name__=='__main__':
    rows=table('systems.csv')
    assert len(rows)==len(set(r['seed'] for r in rows))==24
    shift=read(root/'artifacts/shift.zip')
    for i,r in enumerate(rows): check(i,r,shift)
