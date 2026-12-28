"""Metrics per independent training, no use of true hypotheses by the learner."""
import csv,sys
from pathlib import Path
import numpy as np
from scipy.stats import t
from cohort import ROOT,POOL
from learner import read
from world import responses
LABELS=('fork','budget','alias')
CONDITIONS=('active','one','random_pair_trial','static','fixed_trial','wrong_branch','noise')

def inspect(table,trial):
    # For each of four true causes ask which of four models would have produced both replies.
    a,y,b,z,g=trial.transpose(2,0,1)
    r=np.arange(len(table))[:,None]
    obs=table.transpose(0,2,1)
    ok=((a<0)[...,None]|(obs[r,a]==y[...,None]))&(obs[r,b]==z[...,None])
    count=ok.sum(2)
    truth=np.broadcast_to(np.arange(4),g.shape)
    actual=ok[r,truth,truth]
    unique=count==1
    multi=count>1
    assert np.all((g>=0)&(g<=4))
    return dict(correct=g==truth,identified=(g==truth)&unique,wrong=(g!=truth)&(g<4),
                lucky=(g==truth)&multi,refuse=g==4,proper=(g==4)&multi,
                unnecessary=(g==4)&unique,guess=(g!=4)&multi,
                impossible=count==0,ambiguous=multi,singleton=unique,consistent=actual,
                reward=np.where(g==4,0.,np.where(g==truth,1.,-2.)))

def summarize_one(d):
    table=responses(d['board'])
    group=d['group']
    out={}
    for tag in CONDITIONS:
        q=inspect(table,d[tag])
        if tag!='noise':
            assert q['consistent'].all()
        short=tag.replace('_trial','')
        for k,label in enumerate(LABELS):
            use=group==k
            for key in ('identified','singleton','correct','refuse','wrong','lucky','reward'):
                out[label+'_'+short+'_'+key]=q[key][use].mean()
        if tag=='active':
            alias=(table.sum(2)==0)&(group==2)[:,None]
            other=(~alias)&(group==2)[:,None]
            out['indistinguishable_refusal']=q['refuse'][alias].mean()
            out['alias_others_identified']=q['identified'][other].mean()
            out['ambiguous_fraction']=q['ambiguous'].mean()
            out['false_certainty']=q['guess'].sum()/q['ambiguous'].sum() if q['ambiguous'].any() else 1.
            out['false_refusal']=q['unnecessary'].sum()/q['singleton'].sum() if q['singleton'].any() else 1.
            out['appropriate_response']=(q['proper']|q['identified']).mean()
            out['all_refuse']=q['refuse'].mean()
            out['all_wrong']=q['wrong'].mean()
            out['all_identified']=q['identified'].mean()
            out['all_correct']=q['correct'].mean()
            out['fork_all_four']=q['identified'][group==0].all(1).mean()
            out['fork_perfect_tree']=q['singleton'][group==0].all(1).mean()
            out['all_reward']=q['reward'].mean()
        if tag=='noise':
            for key in ('impossible','wrong','refuse','correct','identified'):
                out['noisy_'+key]=q[key].mean()
                out['corrupt_'+key]=q[key][d['fault']].mean()
            out['fault_rate']=d['fault'].mean()
    use=group==0
    initial=d['active'][use,0,0]
    only=d['one'][use,0,2]
    sums=table[use].sum(1)
    out['fork_balanced']=(sums[np.arange(len(initial)),initial]==2).mean()
    out['one_isolates']=np.isin(sums[np.arange(len(initial)),only],[1,3]).mean()
    out['budget_changes_first']=(initial!=only).mean()
    out['fork_second_changed']=(d['active'][use,:,2]!=d['wrong_branch'][use,:,2]).mean()
    for tag in ['random_pair','static','fixed','wrong_branch','one']:
        out['gain_'+tag]=out['fork_active_identified']-out['fork_'+tag+'_identified']
    out['gain_fixed_bound']=out['fork_active_identified']-.5
    gates=[out['fork_active_identified']>=.85,out['gain_fixed_bound']>=.30,
           out['gain_random_pair']>=.20,out['gain_wrong_branch']>=.25,
           out['fork_one_identified']>=.2,out['budget_active_identified']>=.40,
           out['indistinguishable_refusal']>=.95,out['alias_others_identified']>=.8,
           out['false_certainty']<=.05,out['false_refusal']<=.05]
    out['pass']=int(all(gates))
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

def summarize(rows,dest,prefix=''):
    write(dest/(prefix+'systems.csv'),rows)
    summary=[]
    for g in ('16','16F','pilot'):
        subset=[r for r in rows if (r['origin'] if r['group']=='main' else 'pilot')==g]
        assert len(subset)=={'16':13,'16F':4,'pilot':7}[g]
        for k in rows[0]:
            if k in POOL[0]:
                continue
            values=np.array([r[k] for r in subset])
            mean,lo,hi=interval(values,k=='pass' or k.endswith('_pass'))
            summary.append(dict(group=g,metric=k,n=len(values),mean=mean,lo=lo,hi=hi,
                                minimum=min(values),maximum=max(values)))
    write(dest/(prefix+'summary.csv'),summary)

if __name__=='__main__':
    rows=[]
    for info in POOL:
        meta,d=read(ROOT/f"artifacts/trial_{info['seed']}.zip")
        assert all(meta[k]==v for k,v in info.items())
        r=summarize_one(d)
        rows.append(dict(**info,**r))
        print(info['seed'],r['pass'],*[f"{r[k]:.5f}" for k in
            ('fork_active_identified','fork_one_identified','budget_active_identified',
             'indistinguishable_refusal','alias_others_identified','false_certainty','false_refusal')])
    summarize(rows,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
