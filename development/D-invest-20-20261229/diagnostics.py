"""Exploratory saved-data checks after locking the primary result."""
from transfer import *
from net import score
def main():
    report=[]
    for src in ['decisions','transfer']:
        data=rows(src)
        for b in sorted({int(x['block']) for x in data}):
            allseed=[]
            for s in SEEDS:
                z=[r for r in data if int(r['block'])==b and int(r['seed'])==s]
                assert all(int(r['available']) for r in z)
                mean=lambda k:float(np.mean([float(r[k]) for r in z]))
                prob=mean('asked')
                expected=prob*mean('always_net')+(1-prob)*mean('immediate_net')
                metrics=dict(request=prob,selective=mean('N_net'),expected_uniform=expected,
                    benefit_uniform=mean('N_net')-expected,benefit_always=mean('N_net')-mean('always_net'),
                    benefit_leader=mean('N_net')-mean('leader_net'),benefit_immediate=mean('N_net')-mean('immediate_net'),
                    always_raw_extra=mean('always_pay')-mean('N_pay'))
                allseed.append(metrics)
                report.append(dict(source=src,block=b,seed=s,**metrics))
            report.append(dict(source=src,block=b,seed='all',**{k:np.mean([v[k] for v in allseed]) for k in metrics}))
        whole=[r for r in report if r['source']==src and r['seed']=='all']
        for k in metrics:
            x=np.array([v[k] for v in whole]);print(src,k,'mean',x.mean(),'positive blocks',sum(x>0))
        print(src,'fixed-choice break-even cost vs always',np.mean([v['always_raw_extra'] for v in whole])/(1-np.mean([v['request'] for v in whole])))
        if src=='decisions':
            for key in ['rescued','wrong_reversal']:
                r=next(r for r in data if int(r[key]))
                test=read('duel'+r['block'])
                a=money(gather(test['k'],test['bits']))[int(r['panel'])]
                print(key,list(r.values())[:17],'fresh',a[int(r['leader_id'])],a[int(r['challenger_id'])], 'rank', r['rank_challenger'])
    former=rows('historical62')
    hist=[]
    for b in range(421,433):
        g,w,gap,obs=original(b)
        p=read(f'history_plan{b}');d=read(f'history_test{b}')
        for j,s in enumerate(SEEDS):
            model=read('A'+str(s))
            x=features(obs);x[:,:,0]=1/120
            v=score(model,x)
            for t in range(10):
                lead=int(p['lead'][j,t]);ch=int(p['chall'][j,t])
                alt=ch if v[t,ch]>v[t,lead] else lead
                old=lambda key:int(d[key][j,t])
                r=next(r for r in data if int(r['block'])==b and int(r['seed'])==s and int(r['panel'])==t)
                assert all(int(r[k+'_id'])==old(k) for k in POL)
                flag=any(a['superior']=='True' and int(a['block'])==b and int(a['generation'])==6+t
                    and int(a['row'])==ch and int(a['seed'])==s for a in former)
                change=bool(int(r['asked']) and old('immediate')==lead and old('N')==ch and int(r['recognize']))
                hist.append(dict(block=b,generation=6+t,seed=s,leader=lead,candidate=ch,among45=int(flag),
                    asked=int(r['asked']),preferred_before=int(old('immediate')==ch),adopted=int(old('N')==ch),
                    would_prefer_size120=int(alt==ch),published_rescue=int(r['rescued']),size120_rescue=int(change and alt==lead)))
    if Path('results/supplement.csv').exists():
        assert rows('supplement')==[{k:str(v) for k,v in x.items()} for x in report]
    else:write('supplement',report)
    write('transfer_size_control',hist)
    for group in [hist,[u for u in hist if u['among45']]]:
        print('transfer',len(group),{k:sum(r[k] for r in group) for k in list(group[0])[5:]})
if __name__=='__main__':main()
