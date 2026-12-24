"""Read-only double-precision replay of all continuations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tests'))
from check_scores import cell,prob,gain,load,zipfile,csv,np

def verify(i,rows):
    seed=8200000+101*i
    error=0.;different=0
    with zipfile.ZipFile(f'../artifacts/paired_{seed}.zip') as src,zipfile.ZipFile(f'artifacts/continuation_{seed}.zip') as z:
        q=load(src,'env/available').astype(int)
        rank=load(src,'env/rank')
        n=len(q)
        for tag,x in [('AB',2),('AC',1)]:
            m={k:load(src,tag+'/mem/1600/'+k) for k in 'WbUuPp'}
            r={k:load(src,tag+'/head/1000/'+k) for k in 'AaBb'}
            base=load(src,tag+'/novel/states')[-1]
            truth=(1-q%2).copy()
            truth[:,[x,3]]=1-truth[:,[x,3]]
            ref=load(z,tag+'/free/actions').astype(int)-1
            for arm in ['free','closed','replay','partial','forced','uniform']:
                pre=tag+'/'+arm+'/'
                act=load(z,pre+'actions').astype(int)-1
                obs=load(z,pre+'observed').astype(int)
                pp=load(z,pre+'pred')
                h=base.copy()
                for j in range(9):
                    p=prob(m,h)
                    error=max(error,np.max(abs(p-pp[j])))
                    correct=(np.take_along_axis(p,q^1,1)>.5)==truth
                    tested=(act[:j]==x).sum(0)
                    row=rows[i,tag,arm,j]
                    for key,v in dict(x=correct[:,x],partner=correct[:,3-x],both=correct[:,1]&correct[:,2],
                                      four=correct.all(1),tested=tested>0,nx=tested,total=(act[:j]>=0).sum(0)).items():
                        assert abs(float(row[key])-v.mean())<1.e-9,(i,arm,tag,j,key)
                    if j==8:break
                    if arm=='replay':want=ref[j]
                    elif arm=='forced':want=np.full(n,x)
                    elif arm=='uniform':want=np.where(j<(ref>=0).sum(0),rank[j].argmin(1),-1)
                    else:
                        v=gain(r,p,q)
                        if arm=='closed':v[:,[1,2]]=-1
                        if arm=='partial':v[:,3-x]=-1
                        order=np.argsort(rank[j],1)
                        opts=np.column_stack([np.full(n,-1),order])
                        val=np.column_stack([np.zeros(n),np.take_along_axis(v,order,1)])
                        want=opts[np.arange(n),val.argmax(1)]
                    a=act[j];different+=int((a!=want).sum())
                    k=np.flatnonzero(a>=0)
                    assert (obs[j,a<0]==255).all()
                    assert (obs[j,k]%8==q[k,a[k]]).all()
                    expected=1-truth[k,a[k]]
                    if arm=='replay':expected^=a[k]==x
                    assert (obs[j,k]//8==expected).all()
                    h[k]=cell(m,h[k],obs[j,k])
                error=max(error,np.max(abs(h-load(z,pre+'end'))))
    print(i,'max_error',error,'different_choices',different)
    assert error<1.e-5 and different==0

if __name__=='__main__':
    with open('results/individual.csv') as f:
        rows={(int(v['pair']),v['member'],v['arm'],int(v['step'])):v for v in csv.DictReader(f)}
    assert len(rows)==16*2*6*9
    for i in range(16):verify(i,rows)
