"""Descriptive post-result analysis. No new outcomes and no change of decision."""
from analyze import *
def main():
    with gzip.open('results/trials.csv.gz','rt') as f:trial=list(csv.DictReader(f))
    offers=[];size=[];compare=[]
    for b in BLOCK:
        l=read(f'lock{b}')
        for s in SEEDS:
            z=l[f'{s}_N_cand'];d=l[f'{s}_N_decision']
            for i,t in enumerate(T[:-1]):
                can=(z[:,i]>=0)&(d>=i)
                offers.append(dict(block=b,seed=s,reserve=40-5*t,at_risk=int((d>=i).sum()),eligible=int(can.sum()),
                    lock=int((d==i).sum()),continued_despite_eligible=int((can&(d>i)).sum())))
    dump('offers',offers)
    for t in (40,30,20,10):
        a=[r for r in offers if r['reserve']==t]
        print(t,{k:sum(r[k] for r in a) for k in ('at_risk','eligible','lock','continued_despite_eligible')},'both',sum(r['lock']>0 and r['continued_despite_eligible']>0 for r in a))
    for mode in ('R','Shuffle','N20','N0','Bypass'):
        a=[r for r in trial if r['policy']==mode]
        print(mode,len(a),sum(int(r['candidate'])>=0 for r in a),sum(int(r['used'])>0 for r in a))
        for t in (0,10,20,30,40):
            q=[r for r in a if int(r['reserve'])==t]
            size.append(dict(policy=mode,reserve=t,n=len(q),has_candidate=sum(int(r['candidate'])>=0 for r in q),
                             share=len(q)/len(a),rejected_good=sum(int(r['veto_good']) for r in q),rejected_bad=sum(int(r['veto_bad']) for r in q)))
    dump('distribution',size)
    for m in ['R','N20','Shuffle','N0','Bypass']:
        for k in ['loss','gain']:
            a=[r for r in trial if r['policy']==m]
            v=[float(r['gross']) for r in a if (float(r['gross'])<0 if k=='loss' else float(r['gross'])>0)]
            compare.append(dict(policy=m,part=k,n=len(v),mean_if_accepted=sum(v)/len(v),contribution_per_panel=sum(v)/len(a)))
    dump('components',compare)
if __name__=='__main__':main()
