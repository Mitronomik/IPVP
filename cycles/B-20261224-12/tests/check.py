import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from trial import *
def test_all():
    r=np.random.default_rng(12801)
    model=Strategy(12802,'float64')
    n=21
    a=r.integers(3,size=(8,n));y=r.integers(2,size=a.shape).astype(bool)
    ret=world_score(a,y)/100
    assert np.array_equal(world_score(np.array([0,1,2,2]),np.array([1,1,0,1])),[100,94,-6,94])
    score=r.random((8,n))
    def calc():
        states=[];values=[];caches=[]
        h,x=first(n,'float64')
        for t in range(8):
            current(x,score[t])
            h,q,c=model.forward(x,h,True)
            states.append(h);values.append(q);caches.append(c)
            feedback(x,a[t],y[t])
        return model.loss(np.array(states),np.array(values),caches,a,ret)
    calc()
    g={k:v.copy() for k,v in model.g.items()}
    errors=[]
    for k,orig in model.p.copy().items():
        for _ in range(4):
            direction=r.normal(size=orig.shape);direction/=np.linalg.norm(direction)
            model.p[k]=orig+1.e-5*direction;hi=calc()
            model.p[k]=orig-1.e-5*direction;lo=calc()
            model.p[k]=orig
            errors.append(abs((hi-lo)/2.e-5-(g[k]*direction).sum()))
    assert max(errors)<1.e-7
    print(len(errors),'directions, maximum gradient error',max(errors))
    sim=Strategy(12804)
    table=r.random((96,24,3))<.5;u=r.random((96,24)).astype('float32')
    d=replay_policy(sim,u,table)
    # Flipping only outcomes of unselected alternatives cannot affect the trajectory.
    flip=~table
    ix=(np.arange(96)[:,None],np.arange(24)[None,:],d['act'])
    flip[ix]=table[ix]
    same(d,replay_policy(sim,u,flip))
    table[32:]=~table[32:]
    assert np.array_equal(d['act'][:33],replay_policy(sim,u,table)['act'][:33])
    print('Only selected past outcomes affect later choices. Costs and timing OK.')
    data=environment(0)
    assert np.array_equal(data['broken'][:32],data['stable'][:32])
    assert np.array_equal(data['broken'][64:],data['stable'][64:])
    assert (data['broken'][32:64]<=data['stable'][32:64]).all()
    assert np.array_equal(data['broken'][:,:512,2],data['stable'][:,:512,2])
    assert np.array_equal(data['broken'][:,512:,1],data['stable'][:,512:,1])
    print('Source labels, hidden fault and matched repair OK.')
if __name__=='__main__':test_all()
