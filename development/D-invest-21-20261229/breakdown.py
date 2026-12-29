"""Saved-result descriptive breakdown. Does not change a decision."""
from analyze import *
import csv
def main():
    report=[]
    for n in NOBS:
        for k in SIZES:
            with gzip.open(f'results/decisions_{n}_{k}.csv.gz','rt') as f:z=list(csv.DictReader(f))
            assert len({(r['block'],r['seed'],r['pair'],r['side']) for r in z})==len(z)
            pos=[a for a in z if int(a['plus'])]
            neg=[a for a in z if not int(a['plus'])]
            assert len(pos)==len(neg)
            for u,v in zip(pos,neg,strict=True):
                assert all(u[f]==v[f] for f in ('block','seed','pair','slot'))
            for b in [*BLOCK,'all']:
                a=[r for r in pos if b=='all' or int(r['block'])==b]
                miss=[r for r in a if not int(r['N_correct'])]
                excluded=sum(not int(r['nominated']) for r in miss)
                untested=sum(int(r['nominated']) and not int(r['asked']) for r in miss)
                declined=sum(int(r['test_slot']) for r in miss)
                assert len(miss)==excluded+untested+declined
                report.append(dict(n=n,k=k,block=b,positive=len(a),miss=len(miss),not_nominated=excluded,
                    nominated_no_test_miss=untested,miss_after_testing_target=declined,mean_target=np.mean([float(r['slot_J']) for r in a])))
            if n==10 and k==5:
                for pol in POL:
                    m=[int(r[pol+'_correct']) for r in neg];p=[int(r[pol+'_correct']) for r in pos]
                    pair=[sum(u==i and v==j for u,v in zip(m,p)) for i,j in [(1,1),(1,0),(0,1),(0,0)]]
                    gross=np.mean([float(r[pol+'_gross']) for r in z])
                    net=gross-0.005*np.mean([int(r[pol+'_ask']) for r in z])
                    ref=next(r for r in rows('policies') if int(r['n'])==10 and int(r['k'])==5 and r['policy']==pol)
                    assert max(abs(u-float(ref[v])) for u,v in [(np.mean(m),'correct_minus'),(np.mean(p),'correct_plus'),(pair[0]/len(p),'double'),(net,'net')])<1e-12
                    print(pol,'both, minus only, plus only, neither',pair,'net',net)
    write('misses',report)
    seen=rows('archive');hist=[]
    for b in range(421,433):
        with np.load(OLD/f'raw/X{b}.npz') as u:gap=u['gaps'][5:]
        for r in seen:
            if int(r['start'])!=b or not int(r['silent']):continue
            t=int(r['generation'])-6
            a=gap[t,int(r['chosen'])]
            hist.append(dict(start=b,generation=t+6,seed=r['seed'],pick=r['chosen'],gross=r['gross'],
                            closed=int(a[1,99]<=128),active_open=int(a[0,99]<=128),asked=r['ask']))
    write('passive_archive',hist)
    print('archive silent leader',len(hist))
    for k in (0,1):
        for j in (0,1):
            s=[r for r in hist if r['active_open']==k and r['closed']==j]
            print('active open',k,'closed',j,'count',len(s),'negative',sum(float(r['gross'])<0 for r in s),'sum gross',sum(float(r['gross']) for r in s))
if __name__=='__main__':main()
