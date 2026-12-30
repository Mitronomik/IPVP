"""Exploratory analysis of locked traces. No new observations or policy changes."""
from analyze import *
def main():
    out=[];profiles=[];stage=[]
    for k in WIDTH:
        with gzip.open(f'results/decisions{k}.csv.gz','rt') as f:rr=list(csv.DictReader(f))
        for mode in POL:
            z=[a for a in rr if a['policy']==mode]
            ref=next(r for r in rows('summary') if int(r['k'])==k and r['policy']==mode)
            assert len(z)==2880
            for metric,column,side in [('found','found',1),('loss','negative',0),('net','net',None),('distinct','distinct',None)]:
                assert abs(float(ref[metric])-np.mean([float(r[column]) for r in z if side==None or int(r['plus'])==side]))<1e-12
        idx={(int(r['block']),2*int(r['pair'])+int(r['side']),int(r['seed']),r['policy']):r for r in rr}
        for b in BLOCK:
            w=read('bank'+str(b));trace=read(f'paths{b}_{k}');e=read('evidence'+str(b))
            for q,s in enumerate(SEEDS):
                for mode in ('N','Greedy','Return','Equal','Fixed4','One'):
                    pre=f'{s}_{mode}_'
                    for i,group in enumerate(w[f'ids{k}'].reshape(-1,k)):
                        r=idx[b,i,s,mode];u=int(r['plus'])
                        pick=trace[pre+'final'][i];counts=trace[pre+'paid'][i]
                        assert pick==int(r['choice'])
                        n=int(counts[pick]) if pick>=0 else 0
                        pred=e['V'][q,n,group[pick]] if n else 0
                        assert pred>0 if n else pick==-1
                        # Counterfactual A estimates use unrequested tape only after decisions have been fixed.
                        final=e['V'][q,8,group[pick]] if n else 0
                        out.append(dict(k=k,block=b,pair=i//2,seed=s,plus=u,policy=mode,choice=pick,
                            doses=n,forecast=pred,expected=r['gross'],full_tape_forecast=final,
                            lost=int(r['negative']),found=int(r['found'])))
                        if mode in ('N','Greedy'):
                            paid=np.zeros(k,int);alive=np.ones(k,bool)
                            for t,c in enumerate(trace[pre+'pick'][i],1):
                                if c!=-1:
                                    paid[c]+=1
                                    if trace[pre+'received'][i,t-1]<=0:alive[c]=False
                                goal=int(r['slot'])
                                stage.append((k,mode,u,t,int((paid>0).sum()),int((~alive).sum()),int(paid[goal]>0),
                                    int(alive[goal] and paid[goal]>0),int(((paid>0)&alive).sum())))
        for mode in ('N','Greedy','Return','Equal','Fixed4','One'):
            for side in (0,1):
                group=[r for r in out if r['k']==k and r['policy']==mode and r['plus']==side]
                for n in range(9):
                    g=[r for r in group if r['doses']==n]
                    profiles.append(dict(k=k,policy=mode,plus=side,doses=n,count=len(g),
                        lost=sum(r['lost'] for r in g),found=sum(r['found'] for r in g),
                        full_nonpositive=sum(r['full_tape_forecast']<=0 and n>0 for r in g),
                        mean_forecast=np.mean([r['forecast'] for r in g]) if g else '',
                        mean_J=np.mean([float(r['expected']) for r in g]) if g else ''))
                if mode in ('N','Greedy'):
                    active=[r for r in group if r['doses']>0]
                    print(k,mode,side,len(active),'one',sum(r['doses']==1 for r in active),'full <=0',sum(r['full_tape_forecast']<=0 for r in active),
                          'pred and actual',np.mean([r['forecast'] for r in active]),np.mean([float(r['expected']) for r in active]))
    write('depth',profiles)
    with gzip.open('results/finalists.csv.gz','xt') as f:
        writer=csv.DictWriter(f,fieldnames=out[0]);writer.writeheader();writer.writerows(out)
    hist=[]
    for k in WIDTH:
        for mode in ('N','Greedy'):
            for u in (0,1):
                for t in range(1,9):
                    g=np.array([r[4:] for r in stage if r[:4]==(k,mode,u,t)])
                    assert len(g)==1440
                    hist.append(dict(k=k,policy=mode,plus=u,step=t,**dict(zip(('tested','eliminated','slot_tested','slot_alive','still_live'),g.mean(0)))))
    write('stages',hist)
    print('All nine policy summary tables verified against individual outcomes.')
if __name__=='__main__':main()
