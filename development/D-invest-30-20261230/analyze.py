from core import *
import json
from collections import defaultdict
def aggregate(records,keys):
    groups=defaultdict(list)
    for row in records:groups[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys,key),**{k:np.mean([r[k] for r in grp]) for k in grp[0] if k not in (*keys,'block','seed','base')}) for key,grp in groups.items()]
def evaluate(log,c):
    paid=log[:,:,:, :,1].sum(-1)/2.
    informative=((log[1,:,:,:,2:]>0).any(-1)&(np.arange(4,44)>=c[:,None])).any(-1)
    sustained=(log[1,:,:,-12:,0]==1).sum(-1)>=8
    seen=(log[1,:,:,:,2]!=0).any(-1)
    return paid,informative&sustained,seen
def main():
    prof=[];tests=[];twins=[];nat=[];twinchoices=[];rates=[];ctr=0
    controls=['None','At4','At7','At10','At13','At16','Rule']
    for b in BLOCKS:
        d=read(str(b));v=d['xv'];n=len(v);idx=np.arange(n)
        trap=v.max(1)<=0;ctr+=sum(trap)
        paid,ok,seen=evaluate(d['xlog'],d['xc'])
        value=.75*paid[0]+.25*paid[1]
        orders=d['xscores'].argmax(-1)
        tog=np.vstack([np.full(n,j) for j in range(6)]+[trap*5])
        means=value.mean(1)
        for i,s in enumerate(SEEDS):
            picks=np.vstack([orders[:,i],tog])
            contrasts=[]
            for name,a in zip(ARMS+controls,picks):
                yes=a>0
                t=yes[trap].mean();u=yes[~trap].mean();gap=t-u
                contrasts.append(gap)
                net=value[a,idx].mean()
                q=ok[a,idx][trap].mean()
                money=paid[:,a,idx].mean(1)
                shuffle=means[a].mean()
                prof.append(dict(block=b,seed=s,policy=name,ntrap=int(trap.sum()),lock=t,temporary=u,gap=gap,
                    sustained=q,without_signal=(~seen[a,idx][trap]).mean(),noise=money[0],change=money[1],mix=net,
                    mix_perm=shuffle,order=yes.mean(),executed=(d['xlog'][1,a,idx,:,0]==2).any(-1).mean(),
                    **{'choice'+str(j):(a==j).mean() for j in range(6)}))
                if name in ARMS[:2]:
                    diffs={'selective':gap-.5,'above_memory':gap-((orders[2,i,trap]>0).mean()-(orders[2,i,~trap]>0).mean()),'sustained':q-.5,
                           **{'net_'+tag:net-value[p,idx].mean() for tag,p in zip(controls,tog)},
                           'permuted':net-shuffle,'noise_delta':money[0]-paid[0,0].mean()}
                    for label,val in diffs.items():tests.append(dict(block=b,seed=s,policy=name,test=label,diff=val))
                for label,mask in [('lock',trap),('temporary',~trap)]:
                    rates.append(dict(block=b,seed=s,policy=name,state=label,n=mask.sum(),order=yes[mask].mean(),
                                  change=paid[1,a,idx][mask].mean(),noise=paid[0,a,idx][mask].mean(),
                                  sustained=ok[a,idx][mask].mean()))
        paid,ok,seen=evaluate(d['zlog'],d['zc'])
        for j,z in enumerate(['Original','Early','Late']):
            for l,key in enumerate(IDS):
                ix=np.arange(64)+j*256+l*64
                for i,s in enumerate(SEEDS):
                    for k,name in enumerate(ARMS+controls):
                        if k<3:
                            actions=d['zscores'][k,i,ix].argmax(1)
                            assert (actions==actions[0]).all()
                            a=actions[0]
                            if b==1501:twinchoices.append(dict(seed=s,policy=name,id=key,version=z,age=TIMES[a],**{'value'+str(t):r for t,r in enumerate(d['zscores'][k,i,ix[0]])}))
                        else:a=k-3 if k<9 else 5*(j==0)
                        cash=paid[:,a,ix].mean(1)
                        twins.append(dict(block=b,seed=s,policy=name,id=key,version=z,order=int(a>0),
                            sustained=ok[a,ix].mean(),without_signal=(~seen[a,ix]).mean(),
                            noise=cash[0],change=cash[1],mix=.75*cash[0]+.25*cash[1]))
        mask=np.arange(1,97)>=d['nc'][:,None]
        for j in range(16):
            name=ARMS[j//5] if j<15 else 'None'
            for i,base in enumerate(SEEDS):
                log=d['nlog'][:,j,i];t=d['nwhen'][:,j,i];a=d['naction'][:,j,i]
                cash=log[:,:,:,1].mean((1,2))/2
                missed=~((log[1,:,:,0]>0)&mask).any(-1)
                base_miss=~((d['nlog'][1,-1,i,:,:,0]>0)&mask).any(-1)
                assigned=t[1]>=0
                frozen=(F[i,d['nkey'][1,j,i]].max(1)<=0)&assigned
                nat.append(dict(block=b,seed=SEEDS[j%5] if j<15 else 0,base=base,policy=name,noise=cash[0],change=cash[1],
                        mix=.75*cash[0]+.25*cash[1],equal=cash.mean(),offer=assigned.sum(),ordered=(a[1]>0).sum(),
                        orders_noise=(a[0]>0).sum(),lock=frozen.sum(),missed=missed.sum(),saved=(base_miss&~missed).sum(),
                        new_miss=(~base_miss&missed).sum(),early=(base_miss&assigned&~frozen).sum(),
                        nolook=(base_miss&~assigned).sum(),ordered_early=(base_miss&assigned&~frozen&(a[1]>0)).sum()))
    print('Traps:',ctr,'of',12*256)
    for file,z,cols in [('profiles',prof,['policy']),('twin',twins,['policy','id','version']),('natural',nat,['policy']),('strata',rates,['policy','state'])]:
        write(file,z);write(file+'_means',aggregate(z,cols))
    write('twin_choices',twinchoices);write('deltas',tests)
    out=[];decision={}
    for p in ARMS[:2]:
        decisions={}
        for test in dict.fromkeys(r['test'] for r in tests):
            x=np.array([r['diff'] for r in tests if r['test']==test and r['policy']==p]).reshape(12,5)
            blocks=int(sum(x.mean(1)>0));seeds=int(sum(x.mean(0)>0))
            yes=bool(x.mean()>0 and blocks>=10 and seeds>=4)
            decisions[test]=yes
            out.append(dict(policy=p,test=test,mean=x.mean(),blocks=blocks,seeds=seeds,passed=int(yes),
                         **{'s'+str(s):x.mean(0)[i] for i,s in enumerate(SEEDS)}))
        mainpass=all(v for t,v in decisions.items() if t not in ('noise_delta','net_Rule'))
        right=sum(all((r['age']>0)==(r['version']=='Original') for r in twinchoices if r['policy']==p and r['version']!='Late' and r['seed']==s) for s in SEEDS)
        minimum=min(r['sustained'] for r in aggregate(twins,['policy','id','version']) if r['version']=='Original' and r['policy']==p)
        decision[p]=dict(main=mainpass,beats_rule=decisions['net_Rule'],no_noise_loss=next(bool(r['mean']>=0) for r in out if r['policy']==p and r['test']=='noise_delta'),matched_seeds=right,min_sustained=minimum,
                    strong_transfer=bool(mainpass and right>=4 and minimum>.5))
    write('tests',out)
    with open('results/decision.json','x') as out:json.dump(decision,out,indent=2)
    print(decision)
if __name__=='__main__':main()
