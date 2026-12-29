"""Independent audit of saved data. Does not import the runner or evaluator."""
from pathlib import Path
import numpy as np
import csv,itertools
root=Path(__file__).resolve().parents[1]
def rows(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

episodes=rows('results/episodes.csv')
systems=rows('results/systems.csv')
parents=rows('audit/cohort.csv')
assert len(parents)==len(set(x['seed'] for x in parents))==len(systems)==24
assert len(episodes)==24*48*8
cube=np.array(list(itertools.product([-1.,1.],repeat=6)))[:,::-1]
low=np.column_stack([np.ones(64),cube,*[cube[:,i]*cube[:,j] for i,j in itertools.combinations(range(6),2)]])
sizes=np.array([512,2048,2048,2048])
price=np.array([0.,.02,.02,.02])
for ix,(row,system) in enumerate(zip(parents,systems)):
    seed=row['seed']
    assert system['seed']==seed and int(seed)==int(row['parent'])+1000000
    with np.load(root/f'artifacts/circuit_{seed}.zip') as data:
        a={k:data[k] for k in data if k!='metadata.json'}
    with np.load(root.parent/'B-20261228-34/artifacts'/('choice_'+row['parent']+'.zip')) as net:
        W,B,V,C=[net['true_'+k] for k in 'wbvc']
    def predict(z):
        return .5+.03*(np.tanh((z-.5)@W/.03+B)@V+C)
    def trigger(scores):
        return scores[1]-.02>scores[0] and max(scores[2:])-.02<=scores[0]
    hits=np.zeros((8,6),int)
    useful=np.zeros(6,int)
    for i in range(48):
        m=i%6
        order=a['order'][i]
        assert sorted(order)==list(range(64)) and sorted(a['axes'][i])==list(range(6))
        assert np.array_equal(order,a['order'][i-m])
        x=cube[order]
        b,c,d,e,f,g=x[:,a['axes'][i]].T
        rule=[b,b*c,b*c*d,b*c*d*e,0*b,np.where(b==1,b*c*d*e,c*f*g)][m]
        w=a['w'][i]
        assert w[0]==0 and abs(w@w-1)<1e-12
        rates=a['probe'][i]/sizes
        shadow=rates.copy()
        shadow[1]=shadow[0]
        on=trigger(predict(rates))
        active=[on]*4+[trigger(rates),True,False,trigger(predict(shadow))]
        assert np.array_equal(active,a['search'][i])
        assert np.allclose(predict(a['checks'][i]/sizes),a['values'][i],atol=1.e-12,rtol=0.)
        # Reconstruct the two original B34 responses and every learned Boolean table.
        y=a['counts'][i]/256.-1.
        old=[]
        for z in (x,low[order,7:]):
            left,_,right=np.linalg.svd(z[:48].T@y,full_matrices=False)
            old.append(np.where((z@left[:,0])[:,None]>=0,right[0],-right[0]))
        probs=a['probabilities'][i]
        for j in range(2):
            assert np.allclose(probs[5+j],.5+.048*rule[48:]*(old[j][48:]@w))
        high=[]
        for j,code in enumerate(a['code'][i]):
            assert 2<=code[0]<=6
            bit=x[:,code[1]]
            for t in range(code[0]-1):
                col=x[:,code[2+t]]
                bit=code[7+2*(bit>0)+(col>0)+4*t]
            assert set(bit)<= {-1,1}
            high.append(1-((bit@low[order]/64)**2).sum())
            target=y[a['perm'][i]] if j==2 else y
            direction=bit[:48]@target
            direction/=np.linalg.norm(direction)
            assert np.allclose(direction,a['action'][i,j])
            assert np.allclose(probs[1+j],.5+.048*rule[48:]*bit[48:]*(direction@w))
        assert np.all(probs[0]==.5) and np.all((probs>=.452)&(probs<=.548))
        for k,start in enumerate(active):
            j=k if k<4 else 0
            rates2=a['checks'][i,j if start else 4]/sizes
            value=(rates2 if k==4 else predict(rates2))-price
            pick=max(range(4) if start else (0,2,3),key=value.__getitem__)
            col=[0,j+1,5,6][pick]
            r=episodes[(ix*48+i)*8+k]
            assert r['seed']==seed and r['mode']=='LPTFXM'[m] and int(r['rep'])==i//6+1
            assert int(r['choice'])==pick==a['choice'][i,k] and int(r['start'])==start
            assert int(r['successes'])==a['exam'][i,col].sum()
            good=probs[col].mean()>.52
            hit=pick==1 and good and max(probs[5:].mean(1))<=.52 and high[j]>.01
            assert int(r['hit'])==hit and int(r['useful'])==good
            hits[k,m]+=hit
            if k==0:
                useful[m]+=good
    starts=a['search'][:,0].reshape(8,6).sum(0)
    gains=hits[:,2:4].sum(1)
    passed=(min(starts[2:4])>=5 and min(hits[0,2:4])>=4 and max(starts[[0,1,4]])<=2
            and min(useful[:2])>=6 and np.count_nonzero(a['choice'][4::6,0])<=1
            and gains[0]>=3+max(gains[1:3]))
    assert int(system['passed'])==passed
print('OK 24 parents, 1152 hidden splits, 4608 programs, 9216 decisions, 24 verdicts')
