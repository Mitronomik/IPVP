from exam import *
out=Path('results')
out.mkdir(exist_ok=True)
import csv
def write(name,rows):
    with open(out/(name+'.csv'),'w') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        c.writeheader();c.writerows(rows)
def analyze():
    decisions={};rows=[];times=[];diffs=[];profiles=[];labels=[];curves=[]
    worlds={k:load(k+'_outcome_0') for k in KINDS}
    for key,d in worlds.items():
        labels.append(dict(world=key,base=d['base'].mean(),wide=d['wide'].mean(),base_ties=(d['base_ties']>1).mean(),
            wide_ties=(d['wide_ties']>1).mean(),fraction_perfect=(d['wide']==0).mean(),
            quartic_if_Q=load('quartic')['extra'].mean() if key=='Q' else ''))
    for s in SEEDS:
        pred=load(f'net_{s}')['forecast']
        scores={}
        def effect(label,v):
            m=v.mean();w=1.96*v.std(ddof=1)/np.sqrt(len(v))
            diffs.append(dict(seed=s,label=label,value=m,lower=m-w,upper=m+w))
            return float(m)
        for pol in POLICIES:
            path=load(f'paths_{s}_{pol}')
            for key,d in worlds.items():
                stem=dict(seed=s,policy=pol,world=key)
                end=path[key+'end']
                up=path['action'][end]==1
                r=states[end,:2].sum(1)
                l=states[end,2:].sum(1)
                p=pred[end]
                high=p[:,0]>=.90
                low=p[:,0]<=.60
                brier=np.where(up,d['wide'],d['base'])
                charge=.08*up+.002*r+.003*l
                total=brier+charge
                scores[pol,key]=dict(up=up,high=high,low=low,total=total,stay_high=high&~up,probes=r+l)
                rows.append(dict(**stem,expand=up.mean(),stay_high=(high&~up).mean(),high=high.mean(),low=low.mean(),
                    unresolved=(~(low|high)).mean(),R=r.mean(),L=l.mean(),queries=(r+l).mean(),median=np.median(r+l),
                    at_cap=((r+l)==16).mean(),brier=brier.mean(),fees=charge.mean(),total=total.mean(),
                    predicted_R=p[:,0].mean(),predicted_L=p[:,1].mean(),predicted_raw=p[:,2].mean(),
                    predicted_wide=p[:,3].mean(),actual_R=d['obs'][:,0,16].mean(),actual_L=d['obs'][:,1,16].mean()))
                for i in range(17):
                    ix=path[key][:,i]
                    draw=ix>=0
                    acts=path['action'][ix[draw]]
                    times.append(dict(**stem,t=i,n=draw.sum(),stop=(acts==0).sum(),expand=(acts==1).sum(),R=(acts==2).sum(),L=(acts==3).sum()))
                if pol=='native':
                    for outcome in [0,1]:
                        for group,mask in [('high',high),('middle',~(high|low)),('low',low)]:
                            profiles.append(dict(**stem,expanded=outcome,group=group,n=((up==outcome)&mask).sum()))
                    for j in (0,1):
                        for i in range(10):
                            idx_=np.minimum((p[:,j]*10).astype(int),9)==i
                            curves.append(dict(**stem,probe='RL'[j],bin=i/10,n=idx_.sum(),
                                p=p[idx_,j].mean() if idx_.any() else '',real=d['obs'][idx_,j,16].mean() if idx_.any() else ''))
        def mix(a):return sum(scores[a,k]['total'] for k in 'HNT')/3.
        gain={}
        for name,value in [('stop',sum(worlds[k]['base'] for k in 'HNT')/3.),
             ('expand',sum(worlds[k]['wide'] for k in 'HNT')/3.+.08),
             ('constant',np.full(4096,.25))]+[(p,mix(p)) for p in POLICIES[1:]]:
            gain[name]=effect('win_vs_'+name,value-mix('native'))
        for key in KINDS:
            for stat,v in scores['native',key].items():effect(key+'_'+stat,v)
        h,n,t=[scores['native',k] for k in 'HNT']
        decisions[s]=dict(separate=bool(h['up'].mean()>.85 and n['up'].mean()<.1 and h['high'].mean()>.8 and n['low'].mean()>.8),
            limit=bool(t['stay_high'].mean()>.70),
            useful=bool(gain['stop']>=.02 and gain['expand']>=.02 and gain['constant']>0),mean_loss=float(mix('native').mean()))
        print(s,decisions[s])
    for key,data in [('summary',rows),('paths',times),('contrast',diffs),('terminal_counts',profiles),('calibration',curves),('models',labels)]:write(key,data)
    (out/'decision.json').write_text(json.dumps(decisions,indent=2)+'\n')
if __name__=='__main__':analyze()
