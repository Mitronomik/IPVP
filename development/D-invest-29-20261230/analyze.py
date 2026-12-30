from exam import *
from collections import defaultdict
import json
def avg(x):return float(np.mean(x))
def collapse(data,keys):
    table=defaultdict(list)
    for d in data:table[tuple(d[t] for t in keys)].append(d)
    numeric=[a for a in data[0] if a not in ['block','seed','policy','world','round','test']]
    return [dict(zip(keys,k),**{t:avg([x[t] for x in v]) for t in numeric}) for k,v in table.items()]
def latency(m,T):
    # Return 96-T if censored. T is zero-based.
    return np.where((np.arange(96)>=T[:,None])&m,np.arange(96),96).min(-1)-T
def transitions(b,d,vals):
    # All final purchases after runs of at least three refusals, previous purchase containing a minus.
    events=[]
    m=d['buy'][:,:5,0]
    prev=np.maximum.accumulate(np.where(m,np.arange(96),-1),axis=-1)
    last=np.concatenate([np.full_like(prev[:,:,:,:1],-1),prev[:,:,:,:-1]],axis=-1)
    negative=(d['signal'][0]<0).any(-1)
    good=m&(last>=0)&(np.arange(96)-last>=4)&negative[np.arange(64)[:,None],last]
    i,p,row,t=np.nonzero(good)
    tt=last[i,p,row,t]+1
    state=d['state'][i,p,0,row,t]
    assert np.array_equal(state,d['state'][i,p,0,row,tt])
    a0=d['age'][i,p,0,row,tt];a=d['age'][i,p,0,row,t]
    before=vals[i,p,state,a0];now=vals[i,p,state,a]
    assert (a0==0).all() and (before<=0).all() and (now>0).all()
    hit=np.zeros_like(m);hit[i,p,row,t]=(before<=0)&(now>0)
    for z in range(len(t)):
        events.append(dict(block=b,seed=SEEDS[i[z]],policy=METHODS[p[z]],stream=row[z],previous=tt[z],restart=t[z]+1,
                          skipped=t[z]-tt[z],history=state[z],age=a[z],clamped=before[z],actual=now[z]))
    return events,hit.any(-1)
def analyze():
    table=read('lookup');v=table['values'];wait=table['wait']
    details=[];time=[];contrasts=[];episodes=[];events=[];census=[]
    for i,s in enumerate(SEEDS):
        for p,name in enumerate(METHODS[:5]):
            for j in range(1,512):
                gap=wait[i,p,j]
                census.append(dict(seed=s,policy=name,id=j,history=bin(j)[3:] or 'empty',steps=int(gap[0]),
                    permanent=int(gap[0]<0),**{f'V{k}':v[i,p,j,k] for k in range(17)}))
    for b in BLOCKS:
        d=read(f'exam{b}');T=d['T'].astype(int);r=np.arange(64)
        buy=d['buy'];cash=d['paid2']/2
        records,strict=transitions(b,d,v);events.extend(records)
        cost=buy.mean(-1)*1.5
        win=cash.mean(-1)
        pair=win[:,:,:2].mean((2,3))
        starts=latency(buy[:,:,1],T)
        stuck=latency(buy[:,:,0],T)
        assert np.array_equal(starts[:,:8],stuck[:,:8])
        pause=~buy[:,:,1,r[:,None],T[:,None]-np.arange(1,4)].any(-1)
        quick=pause&(starts<16)
        lift=(buy[:,:,1,r[:,None],T[:,None]+np.arange(16,32)].astype(float)-buy[:,:,0,r[:,None],T[:,None]+np.arange(16,32)]).mean(-1)
        for i,s in enumerate(SEEDS):
            common=dict(block=b,seed=s)
            tests={'strict_majority':avg(strict[i,0])-.5,
                   'strict_NoAge':avg(strict[i,0])-avg(strict[i,1]),
                   'strict_StaticTrain':avg(strict[i,0])-avg(strict[i,2]),
                   'quick_majority':avg(quick[i,0])-.5,'late_uplift':avg(lift[i,0])}
            for p,name in enumerate(METHODS):
                if p not in (0,4):tests['net_'+name]=pair[i,0]-pair[i,p]
                if name in ('NoAge','Periodic'):
                    for j in (4,5):tests[ENVS[j]+'_'+name]=avg(win[i,0,j])-avg(win[i,p,j])
                obs=((d['signal'][1,:,:,0]!=0)&buy[i,p,1])
                seen=latency(obs,T)
                episodes.append(dict(**common,policy=name,strict=int(strict[i,p].sum()) if p<5 else '',
                    paused=int(pause[i,p].sum()),resumed=int(quick[i,p].sum()),
                    untested=int(sum(starts[i,p]==96-T)),without_new_info=int(sum(seen==96-T)),
                    late_lift=avg(lift[i,p]),overall=pair[i,p],mean_delay16=avg(np.minimum(starts[i,p],16)),
                    mean_noise_budget_delay16=avg(np.minimum(stuck[i,p],16))))
                for j,env in enumerate(ENVS):
                    m=buy[i,p,j];reg=d['envs'][j]
                    details.append(dict(**common,policy=name,world=env,rate=avg(m),cost=avg(cost[i,p,j]),net=avg(win[i,p,j]),
                        expected=avg(m*np.where(reg,4.,-1.5)),budget=avg(m.sum(1)),zero=avg(~m.any(1)),
                        missed_stable=avg((reg==1)&~m),redundant_noise=avg((reg==0)&m)))
            for key,delta in tests.items():contrasts.append(dict(**common,test=key,delta=delta))
        for p,name in enumerate(METHODS):
            for j,env in enumerate(ENVS):
                for t in range(96):
                    time.append(dict(block=b,policy=name,world=env,round=t+1,rate=avg(buy[:,p,j,:,t]),net=avg(cash[:,p,j,:,t])))
            for t in range(-16,32):
                for j in [0,1,2,3]:
                    relative.append(dict(block=b,policy=name,world=ENVS[j],round=t,rate=avg(buy[:,p,j,r,T+t]),net=avg(cash[:,p,j,r,T+t])))
        save(f'delay{b}',pause=pause,quick=quick,first=starts,noise_first=stuck,censored=(starts==96-T),lift=lift,strict=strict)
    write('detail',details);write('summary',collapse(details,['policy','world']));write('seeds',collapse(details,['seed','policy','world']))
    write('time',collapse(time,['policy','world','round']));write('aligned',collapse(relative,['policy','world','round']))
    write('restart',episodes);write('events',events);write('states',census);write('deltas',contrasts)
    out=[];passed={}
    for key in dict.fromkeys(t['test'] for t in contrasts):
        a=np.array([t['delta'] for t in contrasts if t['test']==key]).reshape(12,5)
        bb=a.mean(1);ss=a.mean(0)
        passed[key]=bool(avg(a)>0 and sum(bb>0)>=10 and sum(ss>0)>=4)
        out.append(dict(test=key,delta=avg(a),blocks=int(sum(bb>0)),ties=int(sum(bb==0)),seeds=int(sum(ss>0)),
                        passed=int(passed[key]),**{f'seed{s}':ss[i] for i,s in enumerate(SEEDS)}))
    write('tests',out)
    allpass=lambda keys:all(passed[k] for k in keys)
    initiative=allpass(['strict_majority','strict_NoAge','strict_StaticTrain'])
    recovery=allpass(['quick_majority','late_uplift'])
    welfare=allpass(['net_'+p for p in ['NoAge','Clamp','StaticTrain','Always','Never']])
    result=dict(initiative=initiative,recovery=recovery,joint=initiative and recovery,
        economic_tests=welfare,practical=initiative and recovery and welfare,
        beats_periodic=passed['net_Periodic'],better_timing=allpass(['net_Even','net_Random']),
        transfer={reg:allpass([reg+'_NoAge',reg+'_Periodic']) for reg in ('Slow','Fast')})
    with open('results/decision.json','x') as f:json.dump(result,f,indent=2)
    print(result)
if __name__=='__main__':
    relative=[];analyze()
