"""Cross-check all random allocation expectations by cycling the recorded budgets, no learner imports."""
from check import np,table,close,eq
from collections import defaultdict

def run():
    data=defaultdict(dict)
    for r in table('stop_episodes.csv'):
        data[r['seed']].setdefault(r['method'],[]).append(r)
    rows=table('allocation_systems.csv')
    assert len(rows)==len(data)==24
    for row in rows:
        cases=data[row['seed']]
        order=[(r['mode'],r['rep']) for r in cases['learned']]
        assert len(set(order))==len(order)==24
        outcomes={}
        for name in ('fixed1','fixed4','fixed16','fixed32'):
            assert order==[(r['mode'],r['rep']) for r in cases[name]]
            key=int(float(cases[name][0]['active']))
            outcomes[key]=np.array([[float(r[k]) for k in ('net','success','accepted')] for r in cases[name]])
        budgets=np.array([int(float(r['active'])) for r in cases['learned']])
        null=np.array([m=='X' for m,j in order])
        for method in ('learned','random','within','adjacent'):
            measures=[]
            if method=='adjacent':
                target=budgets.mean()
                lo=max(q for q in outcomes if q<=target)
                hi=min(q for q in outcomes if q>=target)
                if lo==hi: measures=[outcomes[lo]]
                else: measures=[((hi-target)*outcomes[lo]+(target-lo)*outcomes[hi])/(hi-lo)]
            else:
                stride={'learned':24,'random':1,'within':3}[method]
                for n in range(0,24,stride):
                    assigned=np.roll(budgets,n)
                    if method=='within': eq(null,np.roll(null,n))
                    measures.append(np.stack([outcomes[b][i] for i,b in enumerate(assigned)]))
            avg=np.mean(measures,axis=0)
            for k,v in dict(net=avg[:,0].mean(),success=avg[~null,1].mean(),noise=avg[null,2].mean(),
                            active=budgets.mean()).items():
                close(v,float(row[method+'_'+k]))
        print(row['seed'],'OK')
if __name__=='__main__': run()
