"""24R paired evaluation at the task level."""
import sys
from pathlib import Path
import numpy as np
from cohort import ROOT,POOL
from metrics import summarize
from learner import read

def endpoint(d):
    mode=d['mode']
    core=mode<4
    weak=mode==4
    gross=np.where(d['answer']==d['truth'][:,:,None],1.,-1.).mean(1)
    net=np.c_[gross-.15,np.zeros(len(mode))]
    out={}
    for n in [48,192]:
        for tag in ['original','adjusted','empirical']:
            pre=f'{tag}_{n}_'
            choice=d[pre+'action']
            q=d[pre+'q']
            gain=net[np.arange(len(choice)),choice]
            stop=choice==3
            solved=np.where(stop,0.,(gain+.15+1.)*.5)
            res=dict(match=(choice[core]==mode[core]).mean(),pay=gain[core].mean(),
                     wasted_stop=stop[mode<3].mean(),correct=solved[core].mean(),
                     mse=((q[core]-gross[core])**2).mean(),
                     W_stop=stop[weak].mean(),W_pay=gain[weak].mean(),W_repeat=(choice[weak]==0).mean())
            for j,name in enumerate('DSMU'):
                use=mode==j
                res[name]=(choice[use]==j).mean()
            res['pass']=int(res['U']>=.8 and min(res[k] for k in 'DSM')>=.65 and
                            res['match']>=.8 and res['wasted_stop']<=.05)
            out.update({pre+k:v for k,v in res.items()})
    for left,right in [('adjusted_48','original_48'),('adjusted_192','original_192'),
                       ('adjusted_192','empirical_192'),('original_192','original_48'),
                       ('adjusted_192','adjusted_48')]:
        for k in ['match','U','pay','mse','W_stop','W_pay']:
            out[f'{left}_vs_{right}_{k}']=out[left+'_'+k]-out[right+'_'+k]
    return out

if __name__=='__main__':
    rows=[]
    for info in POOL:
        meta,d=read(ROOT/f"artifacts/adjust_{info['seed']}.zip")
        assert all(meta[k]==v for k,v in info.items())
        r=endpoint(d)
        rows.append(dict(**info,**r))
        print(info['seed'],*[r[key+'_pass'] for key in ['original_48','adjusted_48','original_192','adjusted_192']],
              *[f"{r[k]:.5f}" for k in ('original_48_U','adjusted_48_U','original_192_U','adjusted_192_U',
                                        'original_192_W_stop','adjusted_192_W_stop')])
    summarize(rows,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results','adjust_')
