"""Exploratory, after 941fc36. Saved predictions only. Never used in the decision."""
from analyze import avg
from world import *
def main():
    out=[]
    for panel,lens in GROUPS.items():
        for b in BLOCKS:
            for L in lens:
                u=read('test%d_%d'%(b,L))
                # The two policy graphs differ only in which of three actions is taken first.
                # All continuations use exactly the saved model outputs.
                for i,seed in enumerate(SEEDS):
                    c=u['old'][i,:,:,0]
                    inferred=(c>=.5).astype(int)
                    tail=u['last'][i,:2].argmax(-1)
                    for k,f in enumerate(FEES):
                        first=u['first'][i,k,:2].argmax(-1)
                        alt=np.where(f<np.where(inferred==1,.5,.3),2,1-inferred)
                        def ret(a):
                            result=0
                            for p in (0,1):
                                for access in (0,1):
                                    weight=.4 if p==access else .1
                                    action=a[p];check=action==2
                                    fin=np.where(check,tail[p,access],action)
                                    result+=weight*np.mean(np.where(fin==1,2.5,4.*access)-f*check)
                            return result
                        out.append(dict(panel=panel,block=b,length=L,seed=seed,fee=f,
                             sign_accuracy=((inferred[0]==0).mean()+(inferred[1]==1).mean())/2,
                             first_same=(alt==first).mean(),native=ret(first),simple=ret(alt),
                             opposite_plan=ret(first[::-1]),difference=ret(alt)-ret(first)))
    write('extra',out)
    write('extra_summary',avg(out,['panel','fee']))
    write('extra_by_seed',avg(out,['panel','fee','seed']))
    ref={(v['panel'],float(v['fee'])):float(v['expected']) for v in rows('summary') if v['method']=='native'}
    for r in rows('extra_summary'):
        assert abs(float(r['native'])-ref[r['panel'],float(r['fee'])])<1e-12
    print(len(out),'rows. Native expected returns match.')
if __name__=='__main__':main()
