"""Descriptive, task-informed comparison. Never imported by the learner."""
import numpy as np
from run35 import COHORT,MODES,CUBE,ROOT,PREV,read,forecast,PRICE,SIZES,unit
from score35 import write

def compare():
    results=[]
    masks=(CUBE[1:]>0)
    products=np.stack([CUBE[:,mask].prod(1) for mask in masks])
    for row in COHORT:
        seed=int(row['seed'])
        _,a=read(ROOT/f'artifacts/circuit_{seed}.zip')
        _,parent=read(PREV/('artifacts/choice_'+row['parent']+'.zip'))
        net={k:parent['true_'+k] for k in ('w','b','v','c')}
        for i in range(48):
            rep,m=divmod(i,6)
            order=a['order'][i]
            y=a['counts'][i]/256.-1.
            scores=products[:,order[:48]]@y
            pick=np.linalg.norm(scores,axis=1).argmax()
            commands=products[pick,order,None]*unit(scores[pick])
            # Only the evaluator reconstructs the world, after choosing a product.
            v=a['w'][i]
            b,c,d,e,f,g=CUBE[order][:,a['axes'][i]].T
            h=[b,b*c,b*c*d,b*c*d*e,0*b,np.where(b>0,c*d*e,c*f*g)][m]
            rng=np.random.default_rng([seed,rep,m,1])
            counts=rng.binomial(512,.5+.048*h[:48,None]*v)
            assert np.array_equal(counts,a['counts'][i])
            rng.random((4,2048))
            tape=rng.random((4,2048))[1]
            exam=rng.random((16,64))
            assert np.array_equal((exam<.5).sum(1),a['exam'][i,0])
            p=.5+.048*h*(commands@v)
            checks=a['checks'][i,0].copy()
            checks[1]=(tape<p[:48].mean()).sum()
            accept=(forecast(net,checks/SIZES)-PRICE).argmax()==1
            eligible=p[48:].mean()>.52 and masks[pick].sum()>2 and a['probabilities'][i,5:].mean(1).max()<=.52
            gain=a['diagnosis'][i,0]-PRICE
            cause=('start' if a['search'][i,0] else
                   'old_positive' if gain[2:].max()>gain[0] else 'table_below')
            results.append(dict(group='pilot' if row['group']=='pilot' else row['origin'],
                seed=seed,rep=rep+1,mode=MODES[m],reason=cause,probe_table=a['probe'][i,1],
                table_margin=gain[1]-gain[0],mask=pick+1,check=checks[1],
                product_expect=p[48:].mean(),product_successes=(exam<p[48:,None]).sum(),
                accepted_if_forced=int(accept),hit_if_forced=int(eligible and accept),
                hit=int(eligible and accept and cause=='start')))
    write('posthoc',results)

if __name__=='__main__':
    compare()
