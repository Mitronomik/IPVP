from core import *
import csv,json
out=Path('results')
out.mkdir(exist_ok=True)
def write(name,rows):
    cols=list(dict.fromkeys(x for row in rows for x in row))
    with open(out/(name+'.csv'),'w') as f:
        writer=csv.DictWriter(f,fieldnames=cols,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def theory(h):
    return .5-25/98*(1-2*h)**8
def main():
    summary=[];curves=[];signals=[];costs=[];diagnostics=[];intervals=[];checks={}
    for s in SEEDS:
        def contrast(label,v,ci=True):
            m=v.mean()
            w=1.96*v.std(ddof=1)/np.sqrt(len(v))
            intervals.append(dict(seed=s,label=label,value=m,lo=m-w if ci else '',hi=m+w if ci else ''))
            return float(m)
        z=load(f'order_{s}')
        for i in range(4):
            diagnostics.append(dict(seed=s,initial='AABB'[i],order=('blocks','alternate')[i%2],
                g24=z['pred'][23,i,1],p24=z['pred'][23,i,0],g32=z['pred'][31,i,1],p32=z['pred'][31,i,0],
                voluntary=z['buy'][32:,i].sum(),ticks=' '.join(map(str,np.flatnonzero(z['buy'][32:,i])+1))))
        for k in ('paired','ramp'):
            panel=load(k)
            target=panel['target']
            tlen,K=panel['rate'].shape
            rate=panel['rate']
            exact=.5-25/98*np.prod(np.stack([1-2*rate[i:tlen-8+i] for i in range(1,9)]),axis=0)
            mismatch=target[:-8]^target[8:]
            phase=128 if K==2 else 96
            start,end=(64,120) if K==2 else (48,88)
            mid=(theory(0)+theory(.09))/2
            arms=['SFS','FSF'] if K==2 else ['ramp']
            masks=load(f'{k}_{s}_buy')
            windows={};totals={}
            for name,b in masks.items():
                stem=f'{k}_{s}_{name}'
                y=load(stem+'_y')['x']
                sq=(y-target)**2
                metrics=dict(share=b,accuracy=(y>=.5)==target,best=(y>=.5)==panel['leader'],
                             brier=sq,cost=sq+.10*b,confidence=np.maximum(y,1-y))
                if name!='old':
                    g=load(stem+'_g')['x']
                    metrics['g']=g
                    metrics['g_brier']=(g[:-8]-mismatch)**2
                    metrics['g_win']=(mid-mismatch)**2-metrics['g_brier']
                head=dict(seed=s,task=k,policy=name)
                totals[name]=metrics['cost'].mean(0).reshape(N,K).mean(1)
                costs.append(dict(**head,**{j:v.mean() for j,v in metrics.items()},count=b.sum()))
                for arm,lab in enumerate(arms):
                    pieces={j:v[:,arm::K].mean(1) for j,v in metrics.items()}
                    for t in range(tlen):
                        curves.append(dict(**head,arm=lab,t=t+1,h=rate[t,arm],exact=exact[t,arm] if t<tlen-8 else '',
                          **{j:v[t] for j,v in pieces.items() if t<len(v)}))
                    for f in range(tlen//phase):
                        ix=slice(f*phase+start,f*phase+end)
                        win={j:v[ix,arm::K].mean(0) for j,v in metrics.items()}
                        windows[name,arm,f]=win
                        summary.append(dict(**head,arm=lab,phase=f+1,h=rate[ix,arm].mean(),exact=exact[ix,arm].mean(),
                                      **{j:v.mean() for j,v in win.items()}))
            for name in totals:
                if name!='native':contrast(k+'_win_'+name,totals[name]-totals['native'],name not in ['period','yoked'])
            if k=='paired':
                diffs=[]
                for name in ('native','common'):
                    for f in range(3):
                        fast=(f+1)%2
                        hi=windows[name,fast,f]
                        lo=windows[name,1-fast,f]
                        diffs.append(contrast(f'{name}_g{f+1}',hi['g']-lo['g']))
                        contrast(f'{name}_rate{f+1}',hi['share']-lo['share'])
                gain=contrast('g_brier_win',np.mean([windows['native',arm,f]['g_win'] for arm in range(2) for f in range(3)],axis=0))
                shifts=[]
                for arm in range(2):
                    for f in (0,1):
                        sign=1 if arm==f else -1
                        shifts.append(contrast(arms[arm]+str(f+1),sign*(windows['native',arm,f+1]['share']-windows['native',arm,f]['share'])))
                wins=[float((totals[key]-totals['native']).mean()) for key in ('period','old')]
                checks[s]=dict(distinguish=min(diffs)>.04 and gain>0,adapt=min(shifts)>=.05,benefit=min(wins)>.002,
                      g_differences=diffs,score_gain=gain,frequency_differences=shifts,win_vs_timer_old=wins)
                print(s,checks[s])
    for key,rows in [('windows',summary),('curves',curves),('totals',costs),('order',diagnostics),('contrasts',intervals)]:write(key,rows)
    (out/'decision.json').write_text(json.dumps(checks,indent=2)+'\n')
if __name__=='__main__':main()
