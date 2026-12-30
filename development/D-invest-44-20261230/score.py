"""Prespecified criteria. Run from the D44 directory."""
from trials import *
import json
def avg(x,mask):return x[mask].mean() if mask.any() else ''
def replay_stats():
    report=[];examples=[]
    for a,s in itertools.product(ARMS,SEEDS):
        for nm in (['all'] if a=='Rel' else WORDS):
            d=read(f'replay{a}{s}_{nm}');y=d['vals'][d['idx']]
            B=d['B'];o=d['op'];win=d['rewards']
            p=probs(y)
            pf=np.where(d['p'][:,None,:],p[...,1],p[...,0]) if a=='Slot' else p[...,0]
            for t in range(12):
                native=np.where(B,o[t,1],o[t,0])
                opposite=np.where(B,o[t,0],o[t,1])
                report.append(dict(arm=a,seed=s,word=nm,t=t,n=len(B),
                    diff=(native!=opposite).mean(),both_B=((native==B)&(opposite==B)).mean(),
                    both_A=((native!=B)&(opposite!=B)).mean(),both_own_first=((native==B)&(opposite!=B)).mean(),
                    both_flip_first=((native!=B)&(opposite==B)).mean(),native_B=(native==B).mean(),
                    imposed_A_to_B=(opposite==B).mean(),F_start_follow=(o[t,0]==0).mean(),
                    I_start_follow=(o[t,1]==0).mean(),pF_startF=pf[t,0].mean(),pF_startI=pf[t,1].mean()))
            for name in (WORDS if nm=='all' else [nm]):
                if nm=='all':
                    ix=np.array([dict(wins=2047,losses=0,lossWins=1023,winLosses=1024)[name]])
                else:ix=np.arange(len(B))
                for first in (0,1):
                    seq=np.where(B[None,:]^first,o[:,1],o[:,0])[:,ix]
                    stay=(seq[1:]!=seq[0]).all(0)
                    examples.append(dict(arm=a,seed=s,word=name,first='BA'[first],n=len(ix),
                        keep_opposite_from_2=stay.mean(),changed_at_2=(seq[1]!=seq[0]).mean(),
                        final_B=(seq[-1]==B[ix]).mean(),
                        actions=''.join('FI'[v] for v in seq[:,0]) if a=='Rel' else ''))
    write('replay',report);write('words',examples)
def match_stats():
    primary={};report=[];effects=[];control=[]
    for a,s in itertools.product(ARMS,SEEDS):
        d=read(f'match{a}{s}');B=d['B']
        scores=d['vals'][d['idx']];p=probs(scores)
        pf=np.where(d['p'][:,None,:],p[...,1],p[...,0]) if a=='Slot' else p[...,0]
        for t in [8,10]:
            decisions={}
            for i,(target,first,last,m) in enumerate(CELLS):
                T=B^target
                choice=d['choice'][t,i]
                correct=choice==T
                odds=(9*19/11)**m
                tag=dict(arm=a,seed=s,decision=t+1,target='BA'[target],first='BA'[first],last='BA'[last],m=m)
                report.append(dict(**tag,n=len(B),right=correct.mean(),choose_B=(choice==B).mean(),
                     p_target=np.where(T,1-pf[t,i],pf[t,i]).mean(),posterior_target=odds/(1+odds)))
                decisions[target,first,last,m]=choice
                if t==10 and m==3:primary[a,s,target,first,last]=correct.mean()
                if t==10:
                    for policy,u in [('B',B),('A',1-B),('first',B^first),('last',B^last),
                                     ('stable_filter',T if m else B)]:
                        control.append(dict(**tag,policy=policy,right=(u==T).mean()))
            for m in range(4):
                for dim in range(3):
                    pairs=[]
                    for x,z in itertools.product((0,1),repeat=2):
                        k=[x,z,m];k.insert(dim,0);k1=k.copy();k1[dim]=1
                        u,v=decisions[tuple(k)],decisions[tuple(k1)]
                        pairs.append([(u!=v).mean(),((u==B)&(v!=B)).mean(),((u!=B)&(v==B)).mean()])
                    change,aligned,reversed_=np.mean(pairs,0)
                    effects.append(dict(arm=a,seed=s,decision=t+1,m=m,factor=['target','first','last'][dim],
                                    changed=change,aligned=aligned,reversed=reversed_,net=aligned-reversed_))
    write('matched',report);write('factors',effects);write('matched_controls',control)
    return primary
def natural():
    curves=[];data={};summary=[]
    for b in BLOCKS:
        z=read(f'base{b}');p=z['p'];truth=world(z);posterior={}
        for a in ARMS:
            d=read(f'free{a}{b}')
            for s in SEEDS:
                code=d[f'code{s}'];pf=d[f'v{s}'][d[f'i{s}']]
                B=code[0,0,0]%2^p[0]
                for ds in ('B','A','noise'):
                    target=B^(ds=='A')
                    case=target if ds!='noise' else np.full_like(B,2)
                    best=np.where(case==2,B,case)
                    ids=np.arange(len(B))
                    for policy in ['native','startB','startA',*REFS]:
                        if policy in REFS:
                            log=np.where(B,z[policy+'1'][:,case,ids],z[policy+'0'][:,case,ids])
                            proba=(log%2==p).astype(float)
                        else:
                            branch=np.zeros_like(B) if policy=='native' else 1+(B^(policy=='startA'))
                            log=code[:,case,branch,ids];proba=pf[:,case,branch,ids]
                        op=log%2^p;hit=op==truth[:,case,ids];win=log<8
                        assert np.array_equal(win,hit|(z['coin']==1))
                        right=op==best
                        ret=right[-3:].all(0)
                        meta=dict(arm=a,seed=s,block=b,world=ds,policy=policy)
                        loss=np.log(1/9);success=np.log(19/11)
                        llr=np.where(win,success,loss)*np.where(right,1,-1)
                        odds=np.vstack([np.zeros((1,len(B))),llr[:-1].cumsum(0)])
                        post=1/(1+np.exp(-odds))
                        if ds!='noise' and policy not in REFS:
                            posterior[f'{a}_{s}_{ds}_{policy}']=post
                        for t in range(12):
                            curves.append(dict(**meta,t=t,choose_T=right[t].mean() if ds!='noise' else '',
                                choose_B=(op[t]==B).mean(),address=hit[t].mean(),success=win[t].mean(),
                                p_follow=proba[t].mean(),posterior_T=post[t].mean() if ds!='noise' else ''))
                        summary.append(dict(**meta,n=len(B),first_follow=(B==0).mean(),
                            retained=ret.mean() if ds!='noise' else '',end_address=hit[-3:].mean(),all_address=hit.mean(),
                            any_T=right[1:].any(0).mean() if ds!='noise' else '',
                            at_2=right[1].mean() if ds!='noise' else '',
                            at_2_then_revert=(right[1]&(~right[2:]).any(0)).mean() if ds!='noise' else '',
                            end_B=(op[-1]==B).mean()))
                        if policy=='native' and ds!='noise':data[a,s,b,ds]=ret.mean()
        from pathlib import Path
        name=f'posterior{b}'
        if Path(f'raw/{name}.npz').exists():
            stored=read(name)
            assert stored.keys()==posterior.keys() and all(np.array_equal(stored[k],v) for k,v in posterior.items())
        else:save(name,**posterior)
    write('blocks',summary)
    for a in ARMS:
        for s in SEEDS:write(f'curves_{a}{s}',[r for r in curves if r['arm']==a and r['seed']==s])
    agg=[]
    for a,ds,policy in itertools.product(ARMS,('A','B','noise'),('native','startB','startA',*REFS)):
        sub=[r for r in summary if (r['arm'],r['world'],r['policy'])==(a,ds,policy)]
        for s in ('all',*SEEDS):
            r=[v for v in sub if s=='all' or v['seed']==s]
            agg.append(dict(arm=a,seed=s,world=ds,policy=policy,**{k:np.mean([v[k] for v in r]) if r[0][k]!='' else ''
                for k in ('first_follow','retained','end_address','all_address','any_T','at_2','at_2_then_revert','end_B')}))
    write('summary',agg)
    return data
def decide(data,primary):
    criteria=[];verdict={}
    for a in ARMS:
        native=set(SEEDS);robust=set(SEEDS);natmean=True;diagmean=True
        for ds in 'AB':
            v=np.array([[data[a,s,b,ds] for b in BLOCKS] for s in SEEDS])
            scores=v.mean(1);passed=int((v.mean(0)>.65).sum())
            native.intersection_update(np.array(SEEDS)[scores>.65].tolist())
            natmean &= bool(scores.mean()>.65 and passed>=10)
            criteria.append(dict(arm=a,test='native_'+ds,threshold=.65,mean=scores.mean(),blocks=passed,
                                 **dict(zip(map(str,SEEDS),scores))))
        for i,j,k in itertools.product([0,1],repeat=3):
            scores=np.array([primary[a,s,i,j,k] for s in SEEDS])
            robust.intersection_update(np.array(SEEDS)[scores>.75].tolist())
            diagmean &= bool(scores.mean()>.75)
            criteria.append(dict(arm=a,test='target%s_first%s_last%s'%tuple('BA'[z] for z in (i,j,k)),
                                 threshold=.75,mean=scores.mean(),blocks='',**dict(zip(map(str,SEEDS),scores))))
        verdict[a]=dict(native_seeds=sorted(native),diagnostic_seeds=sorted(robust),both=sorted(native&robust),
          native=natmean and len(native)>=4,diagnostic=diagmean and len(robust)>=4,
          strong=natmean and diagmean and len(native&robust)>=4)
    write('criteria',criteria);out=json.dumps(verdict,indent=2)
    with open('results/decision.json','x') as f:f.write(out+'\n')
    print(out)
if __name__=='__main__':
    check();replay_stats();decide(natural(),match_stats())
