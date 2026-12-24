"""Cross actual recorded observations and prior strength, with unchanged weights."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
from score import *
from independent import cell,pred

def run(i):
    g=seed_for(i)
    net,_=restore(ROOT/'artifacts'/f'learn_{g}.zip',i)
    path=ROOT/'artifacts'/f'trial_{g}.zip'
    out={};rows=[];worst=0.
    with zipfile.ZipFile(path) as z:
        sign=get(z,'env/sign')
        y=np.stack([1-sign,sign])
        for prior in ('weak','strong'):
            h=get(z,prior+'/pre')
            for trace in ('weak/free','strong/free','weak/oracle'):
                obs=get(z,trace+'/obs')
                state=np.stack([use(net,h,x) for x in obs])
                p=net.predict(state)[:,:,:2]
                prefix=prior+'/'+trace+'/'
                if trace.startswith(prior):
                    assert np.array_equal(state,get(z,trace+'/state'))
                    assert np.array_equal(p,get(z,trace+'/post'))
                out[prefix+'state']=state
                out[prefix+'pred']=p
                m={k:v.astype(float) for k,v in net.p.items()}
                for side in range(2):
                    v=np.zeros((W,D))
                    for u in np.vstack([get(z,prior+'/history'),obs[side]]):v=cell(m,v,u.astype(int))
                    chk=pred(m,v)[:,:2]
                    worst=max(worst,abs(chk-p[side]).max())
                    assert np.array_equal(chk>.5,p[side]>.5)
                hit=hits(p[:,:,1],y)
                rows.append(dict(seed=g,prior=prior,trace=trace,joint=both(p[:,:,1],y).mean(),
                    correct_history=hit[0].mean(),mistaken_history=hit[1].mean(),
                    mistaken_confidence=np.where(y[1],p[1,:,1],1-p[1,:,1]).mean()))
    assert worst<1.e-5
    print(g,worst,'independent labels identical')
    dest=Path('artifacts')/f'cross_{g}.zip'
    if dest.exists():
        with zipfile.ZipFile(dest) as z:
            for k,v in out.items():assert np.array_equal(v,get(z,k))
    else:write(dest,dict(seed=g,source=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()),out)
    return rows

if __name__=='__main__':
    rows=[row for i in range(5,21) for row in run(i)]
    write_csv('results/individual.csv',rows)
    write_csv('results/summary.csv',summarize(rows,['prior','trace']))
