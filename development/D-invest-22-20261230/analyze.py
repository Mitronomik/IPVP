"""Score retained policies. One row per decision plus full allocation histories in NPZ."""
from allocate import *
import csv
PRICE=Q(5,1000)
def clean(d):return {k:float(v) if isinstance(v,Q) else v for k,v in d.items()}
def mean(v):return sum(v,Q(0))/len(v) if len(v) else None
def records(b,k,z,y,j):
    ids=z[f'ids{k}'].reshape(-1,k)
    t=z[f'target{k}'].repeat(2)
    plus=z[f'plus{k}'].ravel()
    out=[]
    for s in SEEDS:
        for mode in POL:
            pre=f'{s}_{mode}_'
            final=y[pre+'final']
            paid=y[pre+'paid']
            path=y[pre+'pick']
            for r,group in enumerate(ids):
                goal=int(t[r]);pos=int(plus[r]);a=int(final[r])
                decision=j[group[a]] if a>=0 else Q(0)
                hit=int(paid[r,goal]);funded=np.flatnonzero(paid[r])
                tested=len(funded)
                passed=goodpass=0
                for c in funded:
                    step=int(np.flatnonzero(path[r]==c)[0])
                    if y[pre+'received'][r,step]>0:
                        passed+=1;goodpass+=int(pos and goal==c)
                excluded=int((~np.unpackbits(y[pre+'mask'][r,-1])[:k].astype(bool)).sum()) if mode in PRUNE else 0
                endgood=int(pos and hit>0 and (mode not in PRUNE or np.unpackbits(y[pre+'mask'][r,-1])[goal]))
                charge=Q(0) if mode in ['Zero','Now'] else PRICE
                out.append(dict(block=b,k=k,pair=r//2,side=r%2,plus=pos,seed=s,policy=mode,
                    slot=goal,slot_id=group[goal],slot_J=j[group[goal]],choice=a,choice_id=group[a] if a>=0 else -1,
                    gross=decision,net=decision-charge,negative=int(decision<0),safe=int(a<0),
                    found=int(pos and a==goal),correct=int(a==goal if pos else a<0),
                    spent=int(paid[r].sum())*5,distinct=tested,unseen=k-tested,excluded=excluded,
                    slot_steps=hit,slot_test=int(hit>0),good_test=int(pos and hit>0),good_pass=goodpass,
                    good_alive=endgood,bad_test=tested-int(pos and hit>0),bad_pass=passed-goodpass,
                    bad_excluded=excluded-int(mode in PRUNE and pos and hit>0 and not endgood),
                    switched=int(np.sum((path[r,1:]!=path[r,:-1])&(path[r,1:]>=0))),
                    path=' '.join(map(str,path[r]))))
    return out
def metrics(a):
    p=[r for r in a if r['plus']];m=[r for r in a if not r['plus']]
    def avg(v,key):return mean([r[key] for r in v])
    def rate(t,b):
        d=sum(r[b] for r in a)
        return Q(sum(r[t] for r in a),d) if d else None
    return dict(found=avg(p,'found'),loss=avg(m,'negative'),wrong_positive=avg(p,'negative'),
        net=avg(a,'net'),gross=avg(a,'gross'),net_plus=avg(p,'net'),net_minus=avg(m,'net'),
        distinct=avg(a,'distinct'),unseen=avg(a,'unseen'),excluded=avg(a,'excluded'),spent=avg(a,'spent'),
        switched=avg(a,'switched'),reach=avg(p,'slot_test'),share_plus=avg(p,'slot_steps')/8,share_minus=avg(m,'slot_steps')/8,
        first_good=rate('good_pass','good_test'),first_bad=rate('bad_pass','bad_test'),
        good_alive=avg(p,'good_alive'),bad_excluded=rate('bad_excluded','bad_test'))
def summarize(allr,k):
    blocks=[];summary=[];byseed=[];checks=[];rawcounts=[]
    for mode in POL:
        a=[r for r in allr if r['policy']==mode]
        for s in [*SEEDS,'all']:
            v=a if s=='all' else [r for r in a if r['seed']==s]
            stats=[]
            for b in BLOCK:
                z=metrics([r for r in v if r['block']==b]);stats.append(z)
                if s=='all':blocks.append(dict(k=k,policy=mode,block=b,**z))
            avg={key:mean([z[key] for z in stats]) if all(z[key]!=None for z in stats) else None for key in z}
            (byseed if s!='all' else summary).append(dict(k=k,policy=mode,seed=s,**avg))
            for u in (0,1):
                q=[r for r in v if r['plus']==u]
                rawcounts.append(dict(k=k,policy=mode,seed=s,plus=u,n=len(q),**{key:sum(r[key] for r in q)
                     for key in list(q[0])[13:-1] if key not in ('gross','net')}))
    diff=[]
    for b in BLOCK:
        x={r['policy']:r for r in blocks if r['block']==b}
        n=x['N']
        rate=None if n['first_good']==None or n['first_bad']==None else n['first_good']-n['first_bad']
        diff.append(dict(k=k,block=b,find_one=n['found']-x['One']['found'],find_equal=n['found']-x['Equal']['found'],
             safety=x['One']['loss']-n['loss'],**{'net_'+m:n['net']-x[m]['net'] for m in ['One','Equal','Replay','Fixed4','Greedy','Return']},
             share=n['share_plus']-n['share_minus'],survive=rate))
    for key in list(diff[0])[2:]:
        v=[r[key] for r in diff if r[key]!=None]
        w=sum(i>0 for i in v)
        ok=len(v)==12 and (mean(v)>=0 if key=='safety' else mean(v)>0 and w>=10)
        checks.append(dict(k=k,contrast=key,n=len(v),win=w,tie=sum(i==0 for i in v),mean=mean(v),
                          met=ok if k==63 else 'descriptive'))
    return dict(blocks=blocks,summary=summary,seeds=byseed,counts=rawcounts,criteria=checks,contrasts=diff)
def main():
    report={}
    for k in WIDTH:
        out=[]
        for b in BLOCK:
            out.extend(records(b,k,read('bank'+str(b)),read(f'paths{b}_{k}'),[x[0] for x in truth(b)]))
        with gzip.open(f'results/decisions{k}.csv.gz','xt') as f:
            w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader()
            w.writerows(clean(r) for r in out)
        print(k,len(out),flush=True)
        for key,v in summarize(out,k).items():report.setdefault(key,[]).extend(v)
    for name,v in report.items():write(name,[clean(r) for r in v])
if __name__=='__main__':main()
