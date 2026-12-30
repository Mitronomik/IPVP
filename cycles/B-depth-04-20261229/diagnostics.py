"""Descriptive decomposition after measuring B-depth-04, never used for scoring."""
import csv,json
from pathlib import Path
import numpy as np


def ci(vec):
    x=np.array(vec)
    m=float(x.mean())
    h=float(2.178813*x.std(ddof=1)/np.sqrt(len(x)))
    return [m,m-h,m+h]


def main():
    root=Path(__file__).resolve().parent/'results'
    with (root/'lines.csv').open() as f:
        rows=list(csv.DictReader(f))
    out={}
    for panel in ('base','new'):
        r=[v for v in rows if v['panel']==panel]
        failures={}
        limits={'I':.10,'C':.10,'O':.10,'I_over_C':.01,'C_over_I':.01,'I_over_fake':.02,
                'vs_random':.005,'vs_no_C':.002,'vs_no_I':.002,'size_response':.05}
        for v in r:
            missed={key:float(v[key]) for key,val in limits.items() if float(v[key])<val}
            if missed:
                failures[v['seed']]=missed
        assert len(failures)==13-sum(int(a['passed']) for a in r)
        values=[]
        for row in r:
            seed=int(row['seed'])
            with np.load(root/f'line{seed}.npz',allow_pickle=False) as d:
                at=lambda name: d[panel+'_'+name]
                x,y,p,offer,q=[at(n) for n in ('x','y','p','offer','choices')]
            a,b=q[:,0],q[:,1]
            u=.25-(p.astype(float)-y[:,None])**2-.01*np.array([1.,2.,2.])
            delta=u[np.arange(len(y)),a]-u[np.arange(len(y)),b]
            cases={'both_spend':(a>0)&(b>0),'net_only':(a>0)&(b==0),'rule_only':(a==0)&(b>0)}
            line={}
            for k,mask in cases.items():
                line[k+'_share']=mask.mean()
                line[k+'_contribution']=(mask*delta).mean()
            assert abs(sum(v for k,v in line.items() if k.endswith('_contribution'))-float(row['vs_rule']))<1e-12
            gain=0.
            for k in (1,3):
                mask=(a>0)&(offer==k)
                prob=(a[mask]==2).mean()
                mixture=prob*u[mask,2]+(1-prob)*u[mask,1]
                gain+=(u[mask,a[mask]]-mixture).sum()/len(y)
                line[f'I_given_{k}_zero']=(a[(offer==k)&(x[:,5]==0)]==2).mean()
                line[f'C_given_{k}_zero']=(a[(offer==k)&(x[:,5]==0)]==1).mean()
                line[f'I_given_{k}_strong']=(a[(offer==k)&(abs(x[:,5])>=3)]==2).mean()
                line[f'C_given_{k}_strong']=(a[(offer==k)&(abs(x[:,5])>=3)]==1).mean()
            line['net_vs_offer_matched_permutation']=gain
            line['accuracy_vs_rule_before_cost']=delta.mean()+.01*((a>0).mean()-(b>0).mean())
            values.append(line)
        out[panel]=dict(failed_thresholds=failures,estimates={k:ci([v[k] for v in values]) for k in values[0]})
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
