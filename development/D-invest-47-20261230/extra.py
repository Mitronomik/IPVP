"""Descriptive reductions only, decisions are fixed by score.py."""
from experiment import *
check()
M=rows('matched');G=rows('game');R=rows('release')
def get(arr,**kw):
    r,=[r for r in arr if all(r[k]==str(v) for k,v in kw.items())]
    return r
agg=[];timing=[];pref=[]
for a in ARMS:
    for s in (*SEEDS,'all'):
        ss=SEEDS if s=='all' else [s]
        for pol in POL:
            data=dict(arm=a,seed=s,policy=pol)
            for L in (6,8):
                sub=[get(M,arm=a,seed=i,L=L,step=L+2,scope='returned',policy=pol) for i in ss]
                den=sum(int(r['n']) for r in sub)
                data['n'+str(L)]=den
                for field in ('joint','protection','recovery','neutral_A'):
                    hits=sum(round(float(r[field])*int(r['n'])) for r in sub)
                    data[field+str(L)]=hits/den
                    if field=='joint':data['hits'+str(L)]=hits
            for key,world,event in [('repair','A','revert'),('preserve','B','protect'),('falseA','B','revert')]:
                row=get(R,arm=a,seed=s,policy=pol,world=world,event=event)
                data[key]=row['rateA' if key=='falseA' else 'rate']
            for world in (*WORLDS,'A','B'):
                r=get(G,arm=a,seed=s,world=world,policy=pol)
                data[world]=float(r['address'])
                data[world+'_late']=float(r['late_address'])
            data['stable']=(data['F']+data['I'])/2
            data['change_late']=(data['FI_late']+data['IF_late'])/2
            agg.append(data)
    for s in SEEDS:
        curves=rows(f'curves{a}{s}')
        for world in (*WORLDS,'A','B'):
            x=[]
            for pol in ['native','hidden']:
                arr=[r for r in curves if r['world']==world and r['policy']==pol]
                x.append(np.array([float(r['address']) for r in arr]).reshape(12,12))
                if pol=='hidden' and world=='A':
                    pref.append(dict(arm=a,seed=s,changed_first=np.mean([float(r['chooseA']) for r in arr if r['step']=='1'])))
            delta=x[1]-x[0]
            timing.append(dict(arm=a,seed=s,world=world,first=delta[:,0].mean(),later=delta[:,1:].mean(),
                               late6=delta[:,6:].mean(),all12=delta.mean(),
                               blocks_better=int((delta.mean(1)>0).sum()),blocks_worse=int((delta.mean(1)<0).sum()),
                               **{f'step{j+1}':x for j,x in enumerate(delta.mean(0))}))
    for world in (*WORLDS,'A','B'):
        items=[r for r in timing if r['arm']==a and r['world']==world]
        timing.append(dict(arm=a,seed='all',world=world,**{k:np.mean([r[k] for r in items]) for k in list(items[0])[3:]}))
write('overview',agg);write('timing',timing);write('first_choice',pref)
for r in agg:
    if r['seed']=='all':
        print(r['arm'],r['policy'],*(f'{100*float(r[k]):.2f}' for k in ['joint6','joint8','repair','preserve','falseA','F','I','A','B','stable','change_late','noise']))
