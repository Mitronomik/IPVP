from exam import *
from collections import defaultdict
import json
def grouped(data,keys):
    groups=defaultdict(list)
    for r in data:groups[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**{j:np.mean([float(r[j]) for r in rows]) for j in rows[0] if j not in (*keys,'seed','block','base')}) for k,rows in groups.items()]
def measure(d):
    buy=np.unpackbits(d['bits'],axis=-1).astype(bool)
    after=np.arange(1,97)>=d['c'][:,None]
    miss=~(after&buy[1]).any(-1)
    ordinary=buy[1]&(np.arange(96)!=d['special'][1,...,None])
    got=after&d['plus'].any(-1)
    back=(ordinary[...,84:].sum(-1)>=8)&(buy[1]&got).any(-1)
    eligible=(d['first'][1,25]>=0)&(d['dead'][1,25]>d['first'][1,25])
    when=d['order'][1];dead=d['dead'][1,25]
    at=eligible&(when==dead);early=eligible&(when>=0)&(when<dead)
    no=eligible&~at&~early
    assert np.array_equal(eligible[None]+np.zeros_like(at),at|early|no)
    fired=at&(d['special'][1]>=0)
    seen=fired&d['plus'].any(-1)[np.arange(len(d['c'])),d['special'][1]]
    return dict(miss=miss,back=back,eligible=eligible,at=at,early=early,no=no,fired=fired,seen=seen)
def main():
    stats=[];targets=[];totals=[];counts=[];series=[];trial=[]
    for block in [*BLOCKS,*range(1501,1513)]:
        d=read(str(block));r=measure(d)
        cash=d['paid2']/(2*96)
        oldmiss=r['miss'][25];dead=d['dead'][1,25];order=d['order'][1]
        for j,(policy,seed) in enumerate(NAMES):
            for i,base in enumerate(SEEDS):
                z=dict(block=block,seed=seed,base=base,policy=policy)
                y=cash[:,j,i].mean(1)
                m=r['miss'][j,i];o=oldmiss[i]
                stats.append(dict(**z,n=len(o),opportunities=r['eligible'][i].sum(),
                    **{k:r[k][j,i].sum() for k in ['at','early','no','fired','seen']},
                    base_miss=o.sum(),missed=m.sum(),rescued=(o&~m).sum(),added=(~o&m).sum(),
                    restored=(o&r['back'][j,i]).sum(),ordered=(order[j,i]>=0).sum(),
                    extra=(d['special'][1,j,i]>=0).sum(),noise_order=(d['order'][0,j,i]>=0).sum(),
                    noise=y[0],change=y[1],mix=.75*y[0]+.25*y[1],equal=y.mean()))
                if i==0:
                    for target in np.flatnonzero(o|r['eligible'][i]|m):
                        targets.append(dict(**z,stream=target,T=d['c'][target],first=1+d['first'][1,25,i,target],
                            lock=1+dead[i,target],eligible=int(r['eligible'][i,target]),order=order[j,i,target]+1,
                            action=d['act'][1,j,i,target],spent=1+d['special'][1,j,i,target],
                            base_miss=int(o[target]),miss=int(m[target]),sustained=int(r['back'][j,i,target])))
        if block in BLOCKS:
            for j in range(5):
                def metric(kind,num,den):
                    trial.append(dict(block=block,seed=SEEDS[j],test=kind,num=float(num),den=int(den)))
                n=r['eligible'][0].sum();miss=oldmiss[0].sum()
                metric('protect',r['at'][j,0].sum()-.5*n,n)
                metric('vs_clock',r['at'][j,0].sum()-r['at'][5+j,0].sum(),n)
                metric('restore',(r['back'][j,0]&oldmiss[0]).sum()-.5*miss,miss)
                mixed=.75*cash[0,:,0]+.25*cash[1,:,0]
                for q in [25,10+j,15+j,5+j,*range(26,33),20+j]:
                    name=NAMES[q][0]
                    if name in ['None','FullFirst','Preview30']:
                        metric('miss_'+name,r['miss'][q,0].sum()-r['miss'][j,0].sum(),len(d['c']))
                    metric('mix_'+name,(mixed[j]-mixed[q]).sum(),len(d['c']))
                metric('noise_delta',(cash[0,j,0]-cash[0,25,0]).sum(),len(d['c']))
    write('by_block',stats);write('paths',targets);write('operands',trial)
    for tag in ['new11','newOthers','archive11','archiveOthers']:
        sub=[r for r in stats if (r['block'] in BLOCKS)==tag.startswith('new') and (r['base']==11)==tag.endswith('11')]
        for p in METHODS:
            z=[r for r in sub if r['policy']==p]
            allcounts={key:sum(int(r[key]) for r in z) for key in list(z[0])[4:-4]}
            totals.append(dict(panel=tag,policy=p,**allcounts,**{key:np.mean([r[key] for r in z]) for key in list(z[0])[-4:]}))
    write('summary',totals)
    tests=[]
    for key in dict.fromkeys(r['test'] for r in trial):
        z=[r for r in trial if r['test']==key]
        num=np.array([r['num'] for r in z]).reshape(12,5);den=np.array([r['den'] for r in z]).reshape(12,5)
        bb=(num.sum(1)>0)&(den.sum(1)>0);ss=num.sum(0)>0
        diff=num.sum()/den.sum() if den.sum() else np.nan
        tests.append(dict(test=key,delta=diff,blocks=bb.sum(),seeds=ss.sum(),empty=(den.sum(1)==0).sum(),
                   passes=int(diff>0 and bb.sum()>=10 and ss.sum()>=4),
                   **{'s'+str(s):x for s,x in zip(SEEDS,num.sum(0)/den.sum(0))}))
    write('tests',tests)
    verdict={r['test']:bool(r['passes']) for r in tests}
    behavior=all(verdict[k] for k in ['protect','vs_clock','restore','miss_None','miss_FullFirst','miss_Preview30'])
    economy=all(verdict['mix_'+k] for k in ['None','FullFirst','Clock','Preview30','At4','At7','At10','At13','At16'])
    result=dict(behavior=behavior,economy=economy,practical=behavior and economy,
                no_noise_loss=bool(tests[-1]['delta']>=0),beats_rule=verdict['mix_Rule'],beats_timer=verdict['mix_Timer'])
    with open('results/decision.json','x') as out:json.dump(result,out,indent=2)
    twins=rows('twins')
    summaries=[]
    for peak in [0,*range(5,17)]:
        z=[r for r in twins if int(r['peak'])==peak]
        summaries.append(dict(peak=peak,n=len(z),order=sum(int(r['action'])>0 for r in z),
                     **{'A'+str(a):sum(int(r['action'])==a for r in z) for a in range(6)}))
    write('twin_summary',summaries)
    print(result)
if __name__=='__main__':main()
