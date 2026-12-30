from experiment import *
from prior.model import write
def pick(y,act):
    return np.take_along_axis(y,act[:,:,None],2)[:,:,0]
def paired(x):
    means=x.mean(1)
    se=means.std(ddof=1)/np.sqrt(R)
    return dict(mean=means.mean(),se=se,low=means.mean()-1.96*se,high=means.mean()+1.96*se,
                positive=(means>0).sum())
def run():
    totals=[];pairs=[];lives=[];profiles=[];decisions=[];conditions=[];base=[]
    for s in SEEDS:
        for i in (1,2):
            z=read(f'plans{s}_{i}');q=read(f'pool{i}')
            t=z['t']
            eligible=(t>0)&(t<=40)
            r=(t>0)&(t<=64)
            ex=np.where(r,.1+.4*(q['state']-.5)*.96**t,0.)
            base.append(dict(seed=s,pool=i,total=len(t),plans=r.sum(),eligible=eligible.sum(),
                 until24=((t>0)&(t<=24)).sum(),d13_expected_per_start=ex.mean(),
                 d13_expected_per_eligible=ex[eligible].mean()))
        a=read('inputs'+str(s))
        early=a['t'][:,N:]<=24
        assert early.any()
        cond={};metrics={}
        for w in WORLDS:
            net=read(f'net{s}_{w}')
            table=read(f'table{s}_{w}')
            other='L' if w=='E' else 'E'
            foreign=read(f'net{s}_{other}')
            if w in ('L','E','N'):
                ref=read(f'net{s}_E')
                for k,v in net.items():
                    if k.startswith('step8_'):assert np.array_equal(v,ref[k])
                    if k in ['act','pay','pred']:assert np.array_equal(v[:,:8],ref[k][:,:8])
            y=read(f'out{s}_{w}')
            act=dict(net=net['act'],table=table['act'],original=np.zeros_like(net['act']),
                     later=np.ones_like(net['act']),skip=np.full_like(net['act'],2),
                     transfer=foreign['act'],oracle=y['oracle'])
            pay={k:pick(y['gain'],v) for k,v in act.items()}
            assert np.array_equal(pay['net'],net['pay']) and np.array_equal(pay['table'],table['pay'])
            exp={k:pick(y['expected'],v) for k,v in act.items()}
            save(f'comparison{s}_{w}',**{k:v[:,N:] for k,v in act.items()},
                 **{'pay_'+k:v[:,N:] for k,v in pay.items()},
                 **{'expected_'+k:v[:,N:] for k,v in exp.items()})
            for k,ac in act.items():
                gain=pay[k][:,N:];choices=ac[:,N:]
                totals.append(dict(seed=s,world=w,policy=k,**paired(gain),
                   expected=exp[k][:,N:].mean(),old=(choices==0).mean(),late=(choices==1).mean(),
                   skip=(choices==2).mean(),old_early=(choices[early]==0).mean(),
                   late_early=(choices[early]==1).mean()))
                if k!='net':
                    pairs.append(dict(seed=s,world=w,relative_to=k,**paired(pay['net'][:,N:]-gain)))
                for j in range(R):
                    lives.append(dict(seed=s,world=w,policy=k,life=j,gain=gain[j].mean(),
                       expected=exp[k][j,N:].mean(),old=(choices[j]==0).sum(),late=(choices[j]==1).sum(),
                       skip=(choices[j]==2).sum()))
            for k,z in [('net',net),('table',table)]:
                for j in range(N+M):
                    v=z['pred'][:,j];choice=z['act'][:,j]
                    profiles.append(dict(seed=s,world=w,policy=k,index=j,phase='learn' if j<N else 'test',
                       v_original=v[:,0].mean(),v_late=v[:,1].mean(),negative=(v[:,0]<0).mean(),
                       old=(choice==0).mean(),late=(choice==1).mean(),skip=(choice==2).mean(),
                       gain=z['pay'][:,j].mean(),expected=exp[k][:,j].mean()))
            neg=(net['pred'][:,N:,0][early]<0).mean()
            ori=pay['original'][:,N:].mean()
            own=net['pay'][:,N:].mean()
            low=paired(pay['net'][:,N:]-pay['original'][:,N:])['low']
            transfer=paired(pay['net'][:,N:]-pay['transfer'][:,N:])['low']
            now=net['act'][:,N:]
            metrics[w]=dict(negative=neg,old=ori,own=own,low=low,adv_transfer=transfer,
                    delay_early=(now[early]==1).mean(),keep_early=(now[early]==0).mean(),skip=(now==2).mean())
            conditions.append(dict(seed=s,world=w,n_early=early.sum(),**metrics[w]))
        l,e,n,d=[metrics[w] for w in WORLDS]
        cond=dict(seed=s,coverage=early.mean()>=.5,loss_L=l['negative']>=.75,
                  loss_N=n['negative']>=.75,protect_E=e['negative']<=.25,
                  old_negative_L=l['old']<0,old_negative_N=n['old']<0,
                  gain_L=l['low']>.04,gain_N=n['low']>.04,delay_L=l['delay_early']>=.75,
                  cancel_N=n['skip']>=.75,keep_E=e['keep_early']>=.75,
                  feedback_L=l['adv_transfer']>.04,feedback_E=e['adv_transfer']>.04)
        cond['joint']=all(v for k,v in cond.items() if k!='seed') if cond['coverage'] else 'UNRESOLVED'
        cond['D13']=('NO_OBSERVED_LOSS' if d['old']>=0 else
                     'CORRECTED' if d['own']>0 and d['low']>0 else 'NOT_CORRECTED')
        decisions.append(cond)
    for k,data in [('base',base),('performance',totals),('pairs',pairs),('lives',lives),
                   ('curve',profiles),('criteria',conditions),('verdict',decisions)]:write(k,data)
if __name__=='__main__':run()
