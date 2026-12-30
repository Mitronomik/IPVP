from model import *
def decide():
    data=rows('periods')
    mats={(int(r['seed']),int(r['period']),r['method']):r for r in data}
    summary=[];verdict=[];ses=[]
    assert len(mats)==len(data)==378
    for s in SEEDS:
        def score(m,k='hit',p=None):
            if p is None:return np.mean([score(m,k,t) for t in BASE])
            return float(mats[s,p,m][k])
        for method in sorted({r['method'] for r in data}):
            summary.append(dict(seed=s,method=method,**{k:score(method,k) for k in list(data[0])[3:]}))
            for metric in ('hit','accuracy'):
                r=[v for v in table if int(v['seed'])==s and v['own_minus']==method
                   and v['metric']==metric and int(v['period']) in BASE]
                assert len(r)==6
                ses.append(dict(seed=s,own_minus=method,metric=metric,
                    difference=np.mean([float(v['difference']) for v in r]),
                    se=np.linalg.norm([float(v['se']) for v in r])/6))
        hit=score('own')
        gap=hit-score('skip')
        perm=hit-score('shuffle')
        acc=score('own','accuracy')
        flash=score('own','flash')
        c1=hit>=.55 and gap>=.20 and perm>=.15
        c2=acc>=.72 and all(acc>score(m,'accuracy') for m in ['skip','rotation','bright']) and flash<=.05
        c3=all(score('own','hit',p)>score('skip','hit',p) for p in BASE)
        weak=c1 and c2 and c3
        better=hit>max(score('interval'),score('replay'))
        transfer=all(score('own','hit',p)>score('skip','hit',p) for p in TEST)
        verdict.append(dict(seed=s,hit=hit,vs_skip=gap,vs_shuffle=perm,accuracy=acc,flash=flash,
                            C1=c1,C2=c2,C3=c3,base=weak,beats_rules=better,transfer=transfer,
                            strong=weak and better and transfer))
        print(*verdict[-1].values())
    for k in ('base','strong'):print(k,all(v[k] for v in verdict))
    write('decision',verdict);write('summary',summary);write('paired_base',ses)
if __name__=='__main__':
    table=rows('paired')
    decide()
