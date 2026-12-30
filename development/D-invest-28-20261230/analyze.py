from exam import *
from collections import defaultdict
import json
def avg(x):return float(np.mean(x))
def collapse(data,keys):
    table=defaultdict(list)
    for d in data:table[tuple(d[t] for t in keys)].append(d)
    numeric=[a for a in data[0] if a not in ['block','seed','policy','world','round','cost','H','stage']]
    return [dict(zip(keys,k),**{t:avg([x[t] for x in v]) for t in numeric}) for k,v in table.items()]
def metrics(k,r,ex,oracle):
    return dict(quota=avg(k),zero=avg(k==0),net=avg(r)/8,expected=avg(ex),gap=avg(oracle-ex))
def analyze():
    details=[];time=[];pairs=[];contrast=[];crows=[];const=[];training=[]
    for i,s in enumerate(SEEDS):
        cal=read(f'cal{s}')
        for k,r in enumerate(cal['reward8'].T):
            crows.append(dict(seed=s,k=k,net=avg(r)/8,selected=int(k==cal['fixed'])))
        trace=read(f'weights{s}')['trace']
        for j,(loss,k,r,fr) in enumerate(trace):
            training.append(dict(seed=s,step=j+1,loss=loss,quota=k,net=r,random=fr))
    for b in BLOCKS:
        d=read(f'exam{b}')
        for j,world in enumerate(REG):
            table=d['expectation'][j]
            best=table.max(-1)
            for k in K:
                const.append(dict(block=b,world=world,policy=f'k{k}',net=avg(d['ledger8'][j,...,k])/8,expected=avg(table[...,k]),gap=avg(best-table[...,k])))
            for p,name in enumerate(POL):
                k=d['k'][:,p,j];r=d['net8'][:,p,j]
                e=np.take_along_axis(np.broadcast_to(table,(5,*table.shape)),k[...,None],-1)[...,0]
                for i,s in enumerate(SEEDS):
                    tag=dict(block=b,world=world,policy=name,seed=s)
                    inactive=~k[i,:,12:].any(1)
                    details.append(dict(**tag,**metrics(k[i],r[i],e[i],best),
                        h2quota=avg(k[i,:,12:]),endquota=avg(k[i,:,-4:]),
                        inactive=avg(inactive),no_info=avg((d['paid'][i,p,j,:,12:]==0).all((1,2))),
                        quota1=avg(k[i,:,0]),**{f'freq{v}':avg(k[i]==v) for v in K}))
                for t in range(24):
                    time.append(dict(block=b,world=world,policy=name,round=t+1,**metrics(k[:,:,t],r[:,:,t],e[:,:,t],best[:,t])))
                for h,c in PAIRS:
                    m=(d['h']==h)&(d['c8']==c)
                    pairs.append(dict(block=b,world=world,policy=name,H=int(h),cost=c/8,**metrics(k[:,m],r[:,m],e[:,m],best[m])))
        for i,s in enumerate(SEEDS):
            z=d['k'][i,0]
            hold=d['probe_k'][i,:3,:,12:].mean(axis=(1,2))
            dh=(hold[:,2:]-hold[:,:2]).mean(1)
            dc=(hold[:,::2]-hold[:,1::2]).mean(1)
            diag=dict(regime=avg(z[0,:,12:])-avg(z[2,:,12:]),length=dh[0],
                   interaction=dh[0]-dh[2],price=dc[0],
                   downshift=avg(z[0,:,-4:])-avg(z[3,:,-4:]),upshift=avg(z[4,:,-4:])-avg(z[2,:,-4:]))
            for name in ('Init','Blank','Fixed','Context','Bayes8'):
                diag['net_vs_'+name]=(avg(d['net8'][i,0,[0,2]])-avg(d['net8'][i,POL.index(name),[0,2]]))/8
            for name,val in diag.items():
                contrast.append(dict(block=b,seed=s,test=name,delta=val))
            for j in range(3):
                for l,(h,c) in enumerate(PAIRS):
                    probes.append(dict(block=b,seed=s,world=REG[j],H=int(h),cost=c/8,quota=hold[j,l]))
    write('calibration',crows);write('training',training);write('detail',details)
    write('seeds',collapse(details,['world','policy','seed']))
    write('blocks',collapse(details,['world','policy','block']))
    write('summary',collapse(details,['world','policy']))
    write('trajectory',collapse(time,['world','policy','round']))
    write('contracts',collapse(pairs,['world','policy','H','cost']))
    write('constant_blocks',const);write('constants',collapse(const,['world','policy']))
    write('probe_detail',probes);write('paired',collapse(probes,['world','H','cost']))
    write('deltas',contrast)
    score=[];passed={}
    for test in dict.fromkeys(d['test'] for d in contrast):
        a=np.array([v['delta'] for v in contrast if v['test']==test]).reshape(12,5)
        bb=a.mean(1);ss=a.mean(0)
        passed[test]=bool(avg(a)>0 and sum(bb>0)>=10 and sum(ss>0)>=4)
        score.append(dict(test=test,difference=avg(a),blocks=int(sum(bb>0)),ties=int(sum(bb==0)),
                     seeds=int(sum(ss>0)),passed=int(passed[test]),**{f'seed{s}':ss[i] for i,s in enumerate(SEEDS)}))
    write('tests',score)
    adapt=all(passed[t] for t in ['regime','length','interaction','price'])
    practical=all(passed['net_vs_'+t] for t in ['Init','Blank','Fixed','Context'])
    decision=dict(adapt=adapt,practical=practical,primary=adapt and practical,
                  switch_both=passed['downshift'] and passed['upshift'],beats_Bayes8=passed['net_vs_Bayes8'])
    with open('results/decision.json','x') as file:json.dump(decision,file,indent=2)
    print(decision)
def census():
    d=read('memory');a=d['states'];n=(a!=0).sum(1);pos=(a>0).sum(1)
    data=[]
    for q,(h,c) in enumerate(PAIRS):
        for size in range(9):
            for hit in range(size+1):
                pick=d['pred'][:,q,(n==size)&(pos==hit)]
                k=pick.argmax(-1)
                data.append(dict(H=int(h),cost=c/8,count=size,plus=hit,states_per_seed=k.shape[1],quota=avg(k),minimum=k.min(),maximum=k.max(),
                         **{f'Q{j}':avg(pick[...,j]) for j in K}))
    write('memory',data)
if __name__=='__main__':
    probes=[];analyze();census()
