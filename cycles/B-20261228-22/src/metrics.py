"""One row per trained system, paired comparisons within the same panels."""
from pathlib import Path
import sys,csv
import numpy as np
from scipy.stats import t
from cohort import ROOT,POOL
from model import read

def scores(d):
    n=len(d['q'])
    rows=np.arange(n)
    out={}
    p=d['p_base']
    mask=p.argmax(1)!=d['p_twin'].argmax(1)
    out['discordant']=int(mask.sum())
    out['graph']=(d['graph']==d['edges_active']).all(1).mean()
    out['graph_twin']=(d['twin']==d['edges_paired']).all(1).mean()
    out['graph_passive']=(d['graph']==d['edges_passive']).all(1).mean()
    out['edge']=(d['graph']==d['edges_active']).mean()
    out['oracle']=p.max(1).mean()
    out['oracle_short']=d['p_short'].max(1).mean()
    for k in sorted(name[4:] for name in d if name.startswith('act_')):
        case=next((x for x in ('short','twin','reverse') if k.endswith(x)),'base')
        actual=d['actual_'+case]
        truth=d['p_'+case]
        action=d['act_'+k]
        pred=d['est_'+k]
        out[k+'_best']=(action==truth.argmax(1)).mean()
        out[k+'_success']=truth[rows,action].mean()
        out[k+'_observed']=actual[rows,action].mean()
        out[k+'_mae']=np.abs(truth-pred).mean()
        out[k+'_brier']=((pred-actual)**2).mean()
    for k in ['state','open','raw']:
        local=d['local_'+k]
        out[k+'_local']=(local.argmax(2)==~d['flip']).mean()
        a=d['act_'+k]
        b=d['act_'+k+'_twin']
        both=(a==p.argmax(1))&(b==d['p_twin'].argmax(1))
        out[k+'_both']=both[mask].mean()
        out[k+'_switch']=(a!=b)[mask].mean()
        out[k+'_false_switch']=(a!=b)[~mask].mean()
        out[k+'_move_short']=(a!=d['act_'+k+'_short']).mean()
        if k!='raw':
            for j in ('swap','off','dummy'):
                out[k+'_change_'+j]=(a!=d['act_'+k+'_'+j]).mean()
                out[k+'_drop_'+j]=out[k+'_success']-out[k+'_'+j+'_success']
    for k in ['passive','known','rule','open','raw','last','state_off','reverse']:
        for metric in ['best','success']:
            out['vs_'+k+'_'+metric]=out['state_'+metric]-out[k+'_'+metric]
    assert np.array_equal(np.take_along_axis(d['common'],d['twin'][:,None,:],2)^d['err'],d['passive_meter'])
    action=d['act_passive']
    out['passive_both']=((action==p.argmax(1))&(action==d['p_twin'].argmax(1)))[mask].mean()
    out['regret']=out['oracle']-out['state_success']
    out['pass']=int(out['graph']>=.9 and out['state_best']>=.75 and
        out['state_short_best']>=.75 and out['vs_passive_best']>=.15 and
        out['state_mae']<.2 and out['state_both']>=.65 and
        out['state_drop_swap']>=.20 and abs(out['state_drop_dummy'])<=.03 and
        out['state_change_swap']>=.80 and out['state_change_dummy']<=.05)
    return out

def write(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:f'{v:.10f}' if isinstance(v,float) else v for k,v in row.items()})

def interval(y,binary):
    n=len(y)
    mean=np.mean(y)
    if binary:
        z=1.959963984540054
        d=1+z*z/n
        center=(mean+z*z/(2*n))/d
        half=z*np.sqrt(mean*(1-mean)/n+z*z/(4*n*n))/d
        return mean,max(0.,center-half),min(1.,center+half)
    half=t.ppf(.975,n-1)*np.std(y,ddof=1)/np.sqrt(n)
    return mean,mean-half,mean+half

def summarize(dest):
    rows=[]
    for info in POOL:
        meta,data=read(ROOT/f"artifacts/run_{info['seed']}.zip")
        assert all(meta[k]==v for k,v in info.items())
        rows.append(dict(**info,**scores(data)))
    write(dest/'systems.csv',rows)
    summary=[]
    for g in ('16','16F','pilot'):
        subset=[r for r in rows if (r['origin'] if r['group']=='main' else 'pilot')==g]
        for k in rows[0]:
            if k in POOL[0]:
                continue
            values=np.array([r[k] for r in subset])
            mean,lo,hi=interval(values,k=='pass')
            summary.append(dict(group=g,metric=k,n=len(values),mean=mean,lo=lo,hi=hi,
                                minimum=min(values),maximum=max(values)))
    write(dest/'summary.csv',summary)
    for r in rows:
        print(r['seed'],r['pass'],*[f"{r[k]:.4f}" for k in
            ('graph','state_best','state_short_best','state_both','state_drop_swap','state_change_dummy')])

if __name__=='__main__':
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
