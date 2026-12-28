"""Saved-only comparisons. Each row for inference is one stream."""
import csv,json
from model import read,SEEDS,WORLDS,T,np,Path
out=Path('results')
out.mkdir(exist_ok=True)
def export(name,rows):
    with open(out/(name+'.csv'),'w') as f:
        z=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        z.writeheader()
        z.writerows(rows)
def policy(d,paths):
    mask=paths['buy']
    for label,post in paths.items():
        if label=='buy': continue
        buy={'never':np.zeros_like(mask),'always':np.ones_like(mask),'yoked':np.roll(mask,1,1)}.get(label,mask)
        yield label,buy,post
    # likelihood ratio of the two leader identities given verified prefix
    odds=6.**(2.*d['start']-4)
    yield 'freeze',np.zeros_like(mask),np.broadcast_to((1+6*odds)/(7*(1+odds)),mask.shape)
def profile(d,buy,p):
    best=d['leader']
    y=d['target']
    true=np.where(best,6/7,1/7)
    loss=(p-y)**2
    return dict(paid=buy,choose_best=((p>=.5)==best),prob_best=np.where(best,p,1-p),
                correct=((p>=.5)==y),brier=loss,cost=loss+.04*buy,
                exact_risk=6/49+(p-true)**2)
def align(x,u,t):
    return x[u[None,:]+np.asarray(t)[:,None],np.arange(len(u))[None,:]]
def calc():
    summary=[];curves=[];contrasts=[];delays=[];cal=[];gates={};detail=[]
    for s in SEEDS:
        stats={}
        for key in WORLDS:
            d=read('test_'+key)
            paths=read(f'paths_{s}_{key}')
            u=d['u']
            for name,b,p in policy(d,paths):
                row=dict(seed=s,world=key,policy=name)
                x=profile(d,b,p)
                r={v:align(z,u,range(-10,15)) for v,z in x.items()}
                for t in range(-10,15):
                    curves.append(dict(**row,t=t,**{v:z[t+10].mean() for v,z in r.items()}))
                blocks={'all':x,'first12':{v:z[10:22] for v,z in r.items()},'late':{v:z[14:22] for v,z in r.items()},
                        'first3':{v:z[10:13] for v,z in r.items()}}
                summaries={}
                for block,values in blocks.items():
                    a={v:z.mean(0) for v,z in values.items()}
                    a['any_buy']=values['paid'].any(0)*1.
                    summary.append(dict(**row,window=block,**{v:z.mean() for v,z in a.items()}))
                    summaries[block]=a
                stats[key,name]=summaries
                t_b=r['paid'][10:22]
                delay=np.where(t_b.any(0),t_b.argmax(0),12)
                for i,n in enumerate(np.bincount(delay,minlength=13)):
                    delays.append(dict(**row,delay=i if i<12 else 'no_check_in_12',n=n))
                if name=='native':
                    q=np.concatenate([read(f'joint_{s}_{key}_{i}')['q'] for i in (0,1)])
                    pa=q[:,:,1]+q[:,:,3]
                    for stage,est in [('before',pa),('after',p)]:
                        for bin_id in range(20):
                            inbin=np.minimum((est*20).astype(int),19)==bin_id
                            cal.append(dict(**row,stage=stage,low=bin_id/20,n=inbin.sum(),
                                p=est[inbin].mean() if inbin.any() else '',real=d['target'][inbin].mean() if inbin.any() else ''))
                    for t in range(-10,15):
                        a=align(pa,u,[t])[0]
                        leader=align(d['leader'],u,[t])[0]
                        detail.append(dict(**row,t=t,pre_leader=np.where(leader,a,1-a).mean(),
                             pre_confidence=np.maximum(a,1-a).mean(),post_leader=r['prob_best'][t+10].mean(),
                             post_confidence=align(np.maximum(p,1-p),u,[t])[0].mean()))
        def get(k,n='native',block='all',v='cost'):
            return stats[k,n][block][v]
        def contrast(label,a):
            m=a.mean()
            w=1.96*a.std(ddof=1)/np.sqrt(a.size)
            contrasts.append(dict(seed=s,label=label,mean=m,lower=m-w,upper=m+w))
            return float(m)
        measures={}
        def add(label,a):measures[label]=contrast(label,a)
        sw=get('switch',block='first3',v='any_buy')
        add('trigger',sw)
        add('trigger_difference',sw-get('stable',block='first3',v='any_buy'))
        for key in ('switch','placebo'):
            add(key+'_best',get(key,block='late',v='choose_best'))
        add('inversion_difference',get('switch','native','late','choose_best')-get('switch','invert','late','choose_best'))
        for n in ('never','yoked'):
            add('switch_win_'+n,get('switch',n,'first12','brier')-get('switch','native','first12','brier'))
        add('stable_penalty',get('stable')-get('stable','freeze'))
        for n in ('always','yoked'):
            add('paired_win_'+n,sum(get(k,n)-get(k) for k in ('switch','placebo'))/2)
        for k in WORLDS:
            for n in ('never','always','yoked','freeze'):
                contrast(k+'_all_win_'+n,get(k,n)-get(k))
        m=measures
        gates[s]=dict(detection=m['trigger']>.65 and m['trigger_difference']>=.40,
           response=min(m['switch_best'],m['placebo_best'])>.75 and m['inversion_difference']>.35,
           forecasting=m['switch_win_never']>.04 and m['switch_win_yoked']>.01,
           economy=m['stable_penalty']<=.015 and min(m['paired_win_always'],m['paired_win_yoked'])>0)
        print(s,gates[s],{k:round(v,5) for k,v in m.items()})
    for name,rows in [('summary',summary),('curves',curves),('contrasts',contrasts),('delays',delays),
                      ('confidence',detail),('calibration',cal)]:export(name,rows)
    (out/'decision.json').write_text(json.dumps(gates,indent=2)+'\n')
if __name__=='__main__':calc()
