"""Exploratory paired recoding on 28R. Only the rating function changes."""
from pathlib import Path
import sys
import numpy as np
from parents import ROOT,ROWS,path
from run28 import run_arm,read,save,proposals,controllers,EDIT
from score28 import stats,snapshot,summarize
from repeat28 import logs,filename

def inverse(net,x):
    return proposals(net,-x)

def symmetric(net,x):
    y=(proposals(net,x)+inverse(net,x))/2
    assert np.array_equal(y,(proposals(net,-x)+inverse(net,-x))/2)
    return y

def main(dest):
    rows=[]
    arrays={}
    for i,info in enumerate(ROWS):
        _,data=read(filename(i))
        _,original=read(path(i))
        conf={k:original[k] for k in ('profile','change','order')}
        frozen={'final':snapshot(logs(original,'live_'),-1)}
        c=controllers(i)
        row=info.copy()
        for size,prefix in ((7,'short_'),(21,'')):
            d={k:v for k,v in data.items() if not k.startswith(('short_','active_'))}
            d['coin']=d['coin'][:,:size]
            d['wflip']=d['wflip'][:,:,:size]
            old=data[prefix+'active_method']
            for name,fn in [('base',proposals),('inverse',inverse),('mean',symmetric)]:
                run_arm(d,c,conf,frozen,'active',rating=fn)
                result=stats(d,'active')
                label=f'n{size}_{name}_'
                for key in ('method','action','answer','prob','passed','value'):
                    a=d['active_'+key]
                    if name=='base':
                        assert np.array_equal(a,data[prefix+'active_'+key])
                    arrays.setdefault(label+key,[]).append(a.copy())
                for key in ('AB_pair','AB_strict','AB_W_edit','U_wait','U_W_edit','S_old'):
                    row[label+key]=result[key]
                row[label+'U_switch']=(old[3]!=d['active_method'][3]).mean()
                row[label+'AB_switch']=(old[1:3]!=d['active_method'][1:3]).mean()
            for k in ('U_W_edit','AB_strict','AB_pair','AB_W_edit'):
                row[f'n{size}_delta_'+k]=row[f'n{size}_mean_'+k]-row[f'n{size}_base_'+k]
        rows.append(row)
        print(info['seed'],*[round(row[k],6) for k in ('n21_inverse_U_switch','n21_base_U_W_edit',
            'n21_mean_U_W_edit','n21_base_AB_strict','n21_mean_AB_strict')])
    summarize(rows,dest,'sym_')
    save(dest/'recoding.zip',dict(series='28S',order=[r['seed'] for r in ROWS]),
         {k:np.stack(v) for k,v in arrays.items()})

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
