from exam import *
from collections import defaultdict
import json
def grouped(data,keys):
    parts=defaultdict(list)
    for r in data:parts[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**{j:np.mean([row[j] for row in z]) for j in z[0] if j not in (*keys,'block','seed')}) for k,z in parts.items()]
def get(archive,panel,L):
    name=panel+str(L)+'_'
    return {k[len(name):]:v for k,v in archive.items() if k.startswith(name)}
def summarize(a,y,truth):
    # first index is either irrecoverable or temporary
    charge=a.mean()
    no_value=(4*truth.mean()+4)/2
    ex=(a[0].mean()*2.5+4-1.5*a[1].mean())/2
    return dict(pair=((a[0]==1)&(a[1]==0)).mean(),reversed=((a[0]==0)&(a[1]==1)).mean(),
           both=((a[0]==1)&(a[1]==1)).mean(),neither=((a[0]==0)&(a[1]==0)).mean(),
           rescue=a[0].mean(),redundant=a[1].mean(),balanced=(1+a[0].mean()-a[1].mean())/2,
           order=charge,actual=y.mean()/2,expected=ex,regret=3.25-ex,
           permuted=charge*2.5+(1-charge)*no_value,missed=1-a[0].mean(),
           extra_cost=1.5*a[1].mean(),cost_of_missing=2.5*(1-a[0].mean()))
def main():
    stats=[];curve=[];lines=[];contrasts=[];verdict={};counter=[];pairs=[]
    for panel,(lens,n,k) in PANEL.items():
        bylen=defaultdict(list)
        for block in BLOCKS:
            file=read(str(block));all_a=[];all_y=[];all_truth=[]
            for L in lens:
                z=get(file,panel,L)
                truth=z['bits'][np.arange(n),(z['q']==1).astype(int)]
                a=z['act'];y=z['pay2']
                all_a.append(a);all_y.append(y);all_truth.append(truth)
                bylen[L].append((a,z['first'][1]))
                for i,seed in enumerate(SEEDS):
                    base=dict(block=block,seed=seed,panel=panel,length=L)
                    lines.append(dict(**base,**summarize(a[0,i],y[0,i],truth)))
                    # Extended deadline. Cycle one is the blocked version in both cases.
                    # One twin remains closed, the other gets Q only on the next cycle.
                    repeat=np.stack([a[0,i,0],a[0,i,0]])
                    assert np.all(z['first'][0]==0) and np.all(z['first'][1]>0)
                    counter.append(dict(**base,same=(repeat[0]==repeat[1]).mean(),
                         balanced=(repeat[0].mean()+1-repeat[1].mean())/2,paired=0.,
                         order=repeat.mean(),open_in_second=np.mean(L+z['first'][1].astype(int))))
                for j in range(n):
                    pairs.append(dict(block=block,panel=panel,length=L,row=j,query=z['q'][j],age=z['d'][j],history=z['h'][j],
                          exit_position=z['first'][1,j],closed_orders=a[0,:,0,j].sum(),open_orders=a[0,:,1,j].sum(),
                          both_correct=((a[0,:,0,j]==1)&(a[0,:,1,j]==0)).sum()))
            a=np.concatenate(all_a,-1);y=np.concatenate(all_y,-1);truth=np.concatenate(all_truth)
            for i,seed in enumerate(SEEDS):
                z={name:summarize(a[j,i],y[j,i],truth) for j,name in enumerate(METHODS)}
                key=dict(block=block,seed=seed,panel=panel)
                stats.extend(dict(**key,method=name,**row) for name,row in z.items())
                q=z['Full']
                p={'pair':q['pair']-.75,'rescue':q['rescue']-.90,'redundant':.20-q['redundant']}
                p.update({'balanced_'+tag:q['balanced']-z[tag]['balanced'] for tag in ['Clock10','D31','Swap']})
                p.update({'net_'+tag:q['actual']-z[tag]['actual'] for tag in ['Always','Never','Clock10','D31']})
                p['net_permuted']=q['actual']-q['permuted']
                contrasts.extend(dict(**key,test=t,diff=d) for t,d in p.items())
        for L,x in bylen.items():
            a=np.concatenate([t[0] for t in x],-1);pos=np.concatenate([t[1] for t in x])
            for t in range(1,L+1):
                m=pos==t
                if m.any():
                    curve.append(dict(panel=panel,length=L,position=t,pairs=m.sum(),closed=a[0,:,0][:,m].mean(),
                       temporary=a[0,:,1][:,m].mean(),pair=((a[0,:,0][:,m]==1)&(a[0,:,1][:,m]==0)).mean(),
                       short_pair=((a[1,:,0][:,m]==1)&(a[1,:,1][:,m]==0)).mean()))
    tests=[]
    for panel in PANEL:
        passed={}
        for tag in dict.fromkeys(r['test'] for r in contrasts):
            v=np.array([r['diff'] for r in contrasts if r['panel']==panel and r['test']==tag]).reshape(12,5)
            b=int(sum(v.mean(1)>0));s=int(sum(v.mean(0)>0))
            passed[tag]=bool(v.mean()>0 and b>=10 and s>=4)
            tests.append(dict(panel=panel,test=tag,delta=v.mean(),blocks=b,seeds=s,passed=int(passed[tag]),
                         **{'s'+str(k):x for k,x in zip(SEEDS,v.mean(0))}))
        verdict[panel]=dict(discrimination=all(val for key,val in passed.items() if not key.startswith('net_')),
                          practical=all(passed.values()))
    verdict['transfer_both_lengths']={k:all(verdict[p][k] for p in ['Long32','Long64']) for k in ['discrimination','practical']}
    for name,data in [('pairs',pairs),('profiles',stats),('summary',grouped(stats,['panel','method'])),
        ('per_seed',grouped(stats,['panel','method','seed'])),('positions',curve),('lengths',grouped(lines,['panel','length'])),
        ('operands',contrasts),('tests',tests),('hidden_future',counter)]:
        write(name,data)
    with open('results/decision.json','x') as out:json.dump(verdict,out,indent=2)
    print(verdict,len(pairs),'pairs')
if __name__=='__main__':main()
