"""Recompute evidence, decisions, deadlines, eligibility and scores without learner imports."""
from pathlib import Path
import numpy as np
import csv,io,zipfile,json,hashlib
root=Path(__file__).resolve().parents[1]
def read(p,prefix=''):
    with zipfile.ZipFile(p) as z:
        return json.loads(z.read('metadata.json')),{
            k[len(prefix):-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False)
            for k in z.namelist() if k.endswith('.npy') and k.startswith(prefix)}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b): np.testing.assert_allclose(a,b,rtol=0,atol=1.e-9)
eq=np.testing.assert_array_equal
def table(filename):
    with (root/'results'/filename).open() as f: return list(csv.DictReader(f))

def verify_arrays(parent,seed,d,reps):
    cost=np.array([0.,.02,.02,.02])
    counts=np.array([512,2048,2048,2048])
    for rep in range(8):
        rng=np.random.default_rng([seed,rep,341])
        side=rng.permutation(np.repeat(np.arange(4,dtype=np.int8),counts))
        for name in ('','mixed_'):
            bits=np.unpackbits(d[name+'trial'][reps==rep],axis=-1)
            rates=np.column_stack([bits[:,side==j].mean(1) for j in range(4)])
            eq(d[name+'rates'][reps==rep],rates)
    a=d['rates']
    b=d['mixed_rates']
    def predict(k,z):
        q=lambda suffix:parent[k+'_'+suffix]
        x=(z-.5)/.03
        return .5+.03*(np.tanh(x@q('w')+q('b'))@q('v')+q('c'))
    boost=a.copy()
    boost[:,1]=d['boost']
    values=[predict('true',a),predict('sham',a),predict('true',a[:,[0,1,3,2]]),predict('true',b),predict('true',boost)]
    close(np.stack(values,axis=1),d['prediction'])
    v0,v1,v2,v3,v4=values
    expected=d['expected']
    eq(expected[:,0],.5)
    decide=lambda x:np.argmax(x-cost,axis=1)
    choices=np.column_stack([decide(z) for z in [v0,v1,v2,a,v3,v4,expected]]+
                             [np.full(len(a),k) for k in [1,2,3]]+[2+a[:,2:].argmax(1)])
    eq(choices,d['choice'])
    actual=expected[np.arange(len(a))[:,None],choices]
    actual[:,4]=d['mixed_expected'][np.arange(len(a)),choices[:,4]]
    close(actual,d['values'])
    # Reconstruct the two dominant response components, allowing either sign.
    for stat,coeff in zip(d['stat'],d['params']):
        gram=stat[:7]
        ridge=gram+np.eye(7)*.02*gram.trace()
        for start,row in zip([7,34],coeff):
            mat=np.linalg.solve(ridge,stat[start:start+27].T).T
            for z,k,size in [(mat[:6],0,6),(mat[6:],14,21)]:
                u,v,s=row[k:k+size],row[k+size:k+size+7],row[k+size+7]
                close(z@v,s*u)
                close(z.T@u,s*v)
                close(np.linalg.eigvalsh(z.T@z)[-1],s*s)
    return choices,actual

def flags(b,v):
    useful=(v-.5)>.02
    found=(b>=2)&useful
    weak=slice(8,24)
    ok=min(found[8:16,0].sum(),found[16:24,0].sum())>=4
    contrast=found[weak,0].sum()-max(found[weak,1].sum(),found[weak,2].sum())>=4
    noise=(b[:8,0]>0).sum()<=1
    return [ok,contrast,noise]

def check(row):
    seed=int(row['seed'])
    p=root/'artifacts'/f'choice_{seed}.zip'
    m,d=read(p)
    src=root.parent/'B-20261228-33/artifacts'/('weak_'+row['parent']+'.zip')
    assert m['sha256']==sha(src)
    info,prior=read(src)
    eq(prior['forced'],d['old_value'])
    eq(prior['new'],d['previous'])
    eq(d['boost'][8:24],d['rates'][24:,1])
    eq(np.sort(d['perm']),np.arange(8192))
    b,v=verify_arrays(d,seed,d,np.tile(np.arange(8),5))
    close(d['expected'][:,1],d['old_value'])
    weak=slice(8,24)
    old=(prior['new'][weak]>=.5)*(prior['forced'][weak]-.5-.02)
    net=v[weak,0]-.5-(b[weak,0]>0)*.02
    lift=(net-old).mean()
    close(lift,float(row['weak_over_previous']))
    strong=min(((v[k:k+8,0]-.5)>.02).sum() for k in (24,32))>=7
    changed=(b[weak,0]!=1)&(b[weak,5]==1)
    intervention=changed.sum()>=12 and (changed&(b[weak,0]>=2)).sum()>=6
    benefit=lift>=.003 and (v[weak,0]-v[weak,4]).mean()>=.005
    pp=flags(b,v)+[strong,intervention,benefit]
    eq(pp,[int(row[k+'_pass']) for k in ('discovery','contrast','noise','strong','intervention','benefit')])
    eq(int(all(pp)),int(row['pass']))
    for i,k in enumerate(m['modes']):
        ids=slice(i*8,(i+1)*8)
        close(float(row[k+'_observed']),np.unpackbits(d['feedback'][ids],axis=1).mean(1)[np.arange(8),b[ids,0]].mean())
        close(float(row[k+'_available']),((d['expected'][ids,2:].max(1)-.5)>.02).mean())
    print(seed,int(all(pp)),'OK')

if __name__=='__main__':
    rows=table('systems.csv')
    assert len(rows)==len(set(r['seed'] for r in rows))==24
    for r in rows: check(r)
