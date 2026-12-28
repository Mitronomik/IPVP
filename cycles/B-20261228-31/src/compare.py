"""31B. Frozen first controller, two matched interventions and an equality grid."""
from pathlib import Path
import numpy as np
import sys
from cohort import ROWS,ROOT,read,path,gates
from score29 import write,summarize


def evaluate(row,details,grid):
    _,d=read(path(row))
    gate={k[5:]:v for k,v in d.items() if k.startswith('gate_')}
    orig=d['exam_loss']
    a,b=orig.T
    probes=dict(original=orig,old_twice=np.c_[a,a],new_twice=np.c_[b,b],reverse=orig[:,::-1])
    out={name:gates(gate,x) for name,x in probes.items()}
    np.testing.assert_allclose(out['original'],d['exam_request'],atol=1.e-14)
    np.testing.assert_allclose(out['old_twice'],d['exam_masked'],atol=1.e-14)
    # Independent direct evaluation of logits.
    for name,x in probes.items():
        h=np.tanh(np.dot((x-gate['mean'])/gate['sd'],gate['w'])+gate['b'])
        np.testing.assert_array_equal(out[name]>=.5,(h*gate['v']).sum(1)+gate['c'][0]>=0)
    modes=np.array(list('LPXTS'))[d['exam_mode']]
    r=dict(row)
    for i,k in enumerate(modes):
        details.append(dict(**row,mode=str(k),rep=d['exam_rep'][i],old=a[i],new=b[i],
                            **{key:v[i] for key,v in out.items()}))
    for k in ('L','P','X','T','S','LP'):
        mask=np.isin(modes,list(k))
        for name,val in out.items():
            r[k+'_'+name]=np.mean(val[mask]>=.5)
            r[k+'_'+name+'_p']=np.mean(val[mask])
        r[k+'_old_effect']=r[k+'_original']-r[k+'_new_twice']
        r[k+'_new_effect']=r[k+'_original']-r[k+'_old_twice']
    for j in range(8,29,2):
        prob=float(gates(gate,np.full(2,j/100)))
        grid.append(dict(**row,loss=j/100,probability=prob,take=int(prob>=.5)))
        r['equal_'+str(j)]=int(prob>=.5)
    return r


if __name__=='__main__':
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
    details,grid=[],[]
    summarize([evaluate(row,details,grid) for row in ROWS],dest,'comparison_')
    write(dest/'comparison_episodes.csv',details)
    write(dest/'comparison_grid.csv',grid)
