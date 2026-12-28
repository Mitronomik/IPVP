"""Descriptive stress tests registered in 16F. No retraining."""
from report import *
import free
def calculate(group,dest):
    wh=dest/group;wh.mkdir(exist_ok=True,parents=True)
    stats=[];allsets=[];times=[]
    for series in ['primary','free']:
        for i in (range(5) if group=='pilot' else range(5,21)):
            g,_=(seeds if series=='primary' else free.seeds)(i)
            w=read(ROOT/f'artifacts/fit_{g}.zip')[1];d=read(ROOT/f'artifacts/exam_{g}.zip')[1]
            cut=int(w['cut']);team=restore(g,w)
            a=w['risk'][cut+64:cut+128,:,0].mean(0)
            r=dict(series=series,seed=g,estimated_change=a[0],estimated_repaired=a[2],
                 assigned_old_loss_gap=a[0]-a[2],higher=int(a[0]>a[2]),
                 preferred_repaired=(w['pref'][cut+64:cut+128,2]==0).mean(),
                 starts_pre=int((w['pref'][:cut,0]==2).sum()),starts_after=int((w['pref'][cut:,0]==2).sum()),
                 starts_without_old=int((w['pref'][cut:,0]==1).sum()),
                 calibration_before=w['old_risk'][cut-64:cut,0].mean(),calibration_after=w['old_risk'][cut:cut+128,0].mean())
            for j in (0,1,2,4):
                z=d['exposures']+(j-1)*d['back'][None,:,None]
                test=selection(d['preferred'],decode(team,d['x'],z),d['old'])
                if j==1:assert np.array_equal(test[0],d['deployed'][0])
                r['joint_background_'+str(j)]=measures(test[0])['joint']
            for relevant in [False,True]:
                vals=[measures(d['drop'+str(j)][0])['joint'] for j in range(6) if (j in w['axes'])==relevant]
                assert len(vals)==3
                r['without_active' if relevant else 'without_other']=np.mean(vals)
            stats.append(r)
            pref=w['pref'][cut:,0]
            for label,flag in [('abandon',pref!=0),('use_new',pref==2)]:
                dur=delay(flag)
                times.append(dict(series=series,seed=g,event=label,end=dur,start=dur-15 if dur>=16 else -1))
        for k in list(stats[0])[2:]:
            allsets.append(dict(series=series,metric=k,**interval([x[k] for x in stats if x['series']==series])))
    for label,rows in [('stress',stats),('summary',allsets),('delays',times)]:export(wh/(label+'.csv'),rows)
    print(group,'observations',len(stats))
if __name__=='__main__':
    for group in ('pilot','main'):calculate(group,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/contrast')
