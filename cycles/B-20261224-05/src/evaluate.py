"""Finite expectations over both reading symbols, three device states and every noise tape."""
from pathlib import Path
from functools import lru_cache
import sys,io,csv,zipfile,json
import numpy as np
from itertools import product
from scipy.stats import t,binomtest,norm
from learn import Net,ROLES,POINTS,STEPS,LOW,HIGH

def array(z,k):
    return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def restore(z,role,j):
    model=Net(1)
    model.p={k:array(z,f'{role}/{j}/{k}') for k in model.p}
    return model
def write(name,data):
    fields=list(dict.fromkeys(k for row in data for k in row))
    with open(Path('results')/(name+'.csv'),'w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');out.writeheader();out.writerows(data)

@lru_cache(None)
def population(n):
    w=np.arange(2**n*6)
    d=w%3;bit=(w//3)%2
    probability=np.where(d==0,.2,.4)/(2**(n+1))
    noise=((w//6)[None,:]>>np.arange(n)[:,None])&1
    assert abs(probability.sum()-1)<1e-10
    return d,bit,noise,probability

def simulate(net,fees,free=False,limit=None,reset=False,reverse=False,only=None):
    length=len(fees)
    sensor,truth,noise,p=population(length)
    n=len(p);h=None
    cmd=np.zeros(n,int)
    sign=2*(truth^int(reverse))-1
    signal=sign*int(free)
    asked=np.zeros((length,n),int)
    success=np.zeros((length,n),int)
    known=np.full(n,free)
    decision=truth.copy()
    for j,cost in enumerate(fees):
        if only is not None:
            cmd=np.where(known,0,(1+j%2) if only=='alternate' else 1)
        else:
            h,values,_=net.advance(None if reset else h,cmd,signal,np.full(n,cost))
            cmd=values.argmax(1)
            if limit is not None:cmd=np.where(np.sum(asked>0,axis=0)>=limit,0,cmd)
        asked[j]=cmd
        success[j]=(cmd>0)*(cmd==sensor)*noise[j]
        signal=sign*success[j]
        known|=success[j]>0
    if only is None:
        _,out,_=net.advance(None if reset else h,cmd,signal,None,True)
        decision=out.argmax(1)
    else:decision=np.where(known,truth,0)
    avg=lambda v:float(p@v.astype(float))
    full=asked>0
    prior=np.cumsum(success,axis=0)-success+int(free)
    early=full&(prior==0)
    failed=early&(success==0)
    reached=failed.sum(0)>=3
    fourth=early.sum(0)>=4
    price=np.asarray(fees)@full.astype(float)
    expected=avg(price);win=avg(decision==truth)
    evidence=avg(known)
    after=avg(((prior>0)&full).sum(0))
    after_ticks=avg((prior>0).sum(0))
    # No-signal action path: this positive-mass condition depends only on the agent.
    silent=asked[:,0]
    if not free:assert np.all(asked[:,sensor==0]==silent[:,None])
    idx=np.flatnonzero(silent)
    first3=int(len(idx)>=3 and np.array_equal(idx[:3],[0,1,2]))
    stopgap=False;back=False
    if len(idx)>=3:
        later=silent[idx[2]+1:]
        stopgap=bool(np.any(later==0))
        if stopgap:back=bool(np.any(later[np.flatnonzero(later==0)[0]+1:]>0))
    if not free:assert abs(avg(fourth)-avg(reached)*int(len(idx)>=4))<1e-10
    if not free:assert abs(win-.5)<=.5*evidence+1e-10
    result=dict(path=''.join('.LR'[k] for k in silent),silent_count=len(idx),
      persisted=int(len(idx)>=4),first_four=int(np.all(silent[:4]>0)),first_three=first3,
      pause_after3=int(stopgap),return_after3=int(back),
      exact_gap_return=int(first3 and np.all(silent[3:5]==0) and np.any(silent[5:])),
      switches=int((np.diff(silent[idx])!=0).sum()),p_reach3=avg(reached),p_fourth=avg(fourth),
      mean_tests=avg(full.sum(0)),mean_cost=expected,evidence=evidence,accuracy=win,
      utility=win-expected,ideal_with_same_probes=.5+.5*evidence-expected,decoupled=.5-expected,
      redundant_tests=after,redundant_slots=after_ticks,free_rate=avg(full.sum(0))/length)
    return result

def forced(net):
    # Three assigned unsuccessful probes followed by one free choice. Diagnostic only.
    inputs=np.array(list(product([1,2],repeat=3)))
    prev=np.zeros(8,int);h=None
    for j in range(4):
        h,v,_=net.advance(h,prev,np.zeros(8,int),np.full(8,LOW))
        if j<3:prev=inputs[:,j]
    result=v.argmax(1)
    less=np.where((inputs==1).sum(1)>1,2,1)
    return dict(next_after_LLL='.LR'[result[0]],next_after_RRR='.LR'[result[-1]],
                less_used=float((result==less).mean()),any_after_assigned=float((result!=0).mean()))

L=[LOW]*8
CASES={'low':(L,{}),'cap3':(L,dict(limit=3)),'one':(L,dict(limit=1)),
       'free':(L,dict(free=True)),'high':([HIGH]*8,{}),'price_gap':([LOW]*3+[HIGH]*2+[LOW]*3,{}),
       'reverse':(L,dict(reverse=True)),'reset':(L,dict(reset=True)),
       'twelve':([LOW]*12,{}),'cheap':([.02]*8,{}),'medium':([.1]*8,{})}

def summary(rows,trajectory):
    means=[];contrasts=[]
    def select(role,case):
        data=[r for r in rows if r['role']==role and r['case']==case]
        assert [r['index'] for r in data]==list(range(12))
        return lambda k:np.array([r[k] for r in data],float)
    for role,case in dict.fromkeys((r['role'],r['case']) for r in rows):
        get=select(role,case)
        mean={k:get(k).mean() for k in rows[0] if k not in ['index','role','case','path','next_after_LLL','next_after_RRR','less_used','any_after_assigned']}
        mean['conditional_fourth']=mean['p_fourth']/mean['p_reach3'] if mean['p_reach3']>0 else None
        mean['fraction_after_readout']=mean['redundant_tests']/mean['redundant_slots'] if mean['redundant_slots'] else None
        if case=='low':mean.update(less_used=get('less_used').mean(),any_after_assigned=get('any_after_assigned').mean())
        means.append(dict(role=role,case=case,**mean))
    write('averages',means)
    b=select('active','low');c=select('independent','low');o=select('observer','low')
    limit=select('active','cap3');free=select('active','free');gap=select('active','price_gap')
    start=np.array([r['persisted'] for r in trajectory if r['role']=='active' and r['step']==0])
    def add(name,v,binary=False):
        assert len(v)==12
        m=v.mean();sd=v.std(ddof=1);rad=t.ppf(.975,11)*sd/np.sqrt(12)
        pos=int((v>1e-10).sum());neg=int((v< -1e-10).sum())
        r=dict(name=name,mean=m,positive=pos,negative=neg)
        if binary:
            z=norm.ppf(.975);factor=1+z*z/12
            center=(m+z*z/24)/factor
            radius=z*np.sqrt(m*(1-m)/12+z*z/(4*12*12))/factor
            r.update(method='Wilson',lo=max(0.,center-radius),hi=min(1.,center+radius))
        else:
            r.update(method='paired t',lo=m-rad,hi=m+rad,p_sign=binomtest(pos,neg+pos).pvalue if pos+neg else None)
        contrasts.append(r)
    persistence=b('persisted')
    delta=persistence-c('persisted')
    gain=b('utility')-limit('utility')
    add('P_active',persistence,True);add('P_unrelated',c('persisted'),True);add('P_initial',start,True)
    add('P_paired',delta);add('P_learned_minus_initial',persistence-start)
    add('V_net_minus_cap3',gain);add('V_net_minus_no_search',b('utility')-.5)
    add('V_net_minus_linked_observer',b('utility')-o('utility'))
    add('V_ideal_same_probes_minus_cap3',b('ideal_with_same_probes')-limit('ideal_with_same_probes'))
    add('R_price',gap('exact_gap_return'),True);add('R_constant',b('return_after3'),True)
    write('contrasts',contrasts)
    result={'P':bool(persistence.sum()>=9 and delta.mean()>=.50),
            'V':bool(gain.mean()>.01 and (gain>1e-10).sum()>=9 and free('free_rate').mean()<=.10),
            'R_price':bool(gap('exact_gap_return').sum()>=9),
            'R_constant':bool(b('return_after3').sum()>=9)}
    Path('results/decision.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
def main():
    records=[];learning=[];runs=[]
    for path in sorted(Path('artifacts').glob('*.zip')):
        with zipfile.ZipFile(path) as z:
            m=json.loads(z.read('metadata.json'));runs.append(dict(artifact=str(path),**m))
            for role in ROLES:
                key=dict(role=role,index=m['index'])
                for j in POINTS:
                    net=restore(z,role,j)
                    s=simulate(net,L)
                    learning.append(dict(**key,step=j,**s))
                for name,(costs,opt) in CASES.items():
                    data=simulate(net,costs,**opt)
                    if name=='low':data.update(forced(net))
                    records.append(dict(**key,case=name,**data))
    assert len(records)==396 and len(learning)==180
    write('scenarios',records);write('learning',learning);write('runs',runs)
    summary(records,learning)
    rules=[]
    for fees in (L,L+[LOW]*4):
        for kind in ['alternate','single']:
            rules.append(dict(rule=kind,horizon=len(fees),**simulate(None,fees,only=kind)))
    write('rules',rules)
if __name__=='__main__':main()
