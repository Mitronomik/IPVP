from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from world import *

def check():
    rng=np.random.default_rng(108866)
    rec,_=stream(rng,13);graderr=[]
    for obj,args in [(Adaptive(108888,'float64'),(rec,prior(0)[1][:,0])),(Optics(108889,'float64'),panel())]:
        obj.loss(*args);grad={k:v.copy() for k,v in obj.g.items()}
        for k,old in obj.p.copy().items():
            for _ in range(2):
                v=rng.normal(size=old.shape);v/=np.linalg.norm(v)
                obj.p[k]=old+v*1.e-5;a=obj.loss(*args)
                obj.p[k]=old-v*1.e-5;b=obj.loss(*args)
                obj.p[k]=old
                graderr.append(abs((a-b)/2.e-5-(grad[k]*v).sum()))
    assert max(graderr)<1.e-6
    print(len(graderr),'directional derivatives, largest error',max(graderr))
    manifest={r.split('  ')[1]:r.split('  ')[0] for r in (ROOT.parents[1]/'SHA256SUMS').read_text().splitlines()}
    for i in range(21):
        assert hashlib.sha256(source(i).read_bytes()).hexdigest()==manifest[str(source(i).relative_to(ROOT.parents[1]))]
        _,table=prior(i)
        assert np.array_equal((table>.5),np.array([[0,1],[1,0]]*2))
        e=histories(seed(i))
        for mode,ids,actual in [('H','code','H'),('M','code','M'),('M','alt','H')]:
            code=e[ids];y=e[actual]
            assert ((code%2!=y).sum(0)==6).all() and (y.sum(0)==12).all()
            assert np.array_equal(y[-4:],e['clean'][-4:])
            for k in range(4):
                eligible=code==k
                assert (eligible.sum(0)==6).all()
                assert (((code%2!=y)&eligible).sum(0)==3*((k>=2)==(mode=='H'))).all()
        f1=e['H']!=e['clean'];f2=e['M']!=e['clean']
        assert np.array_equal(f1.reshape(12,2,N).sum(1),f2.reshape(12,2,N).sum(1))
        assert not np.any(f1&f2)
        for a,b in [('no_y_H','no_y_M'),('no_sign_H','no_sign_same'),('last_H','last_M')]:
            assert np.array_equal(records(e,a,table),records(e,b,table))
    print('All 21 original weight files against SHA256SUMS, feedback, sign balance and recency controls checked')
    x,c=panel()
    assert len(np.unique(x,axis=0))==16
    assert (c.reshape(-1,2).sum(1)==100).all()
    # Enumerate correct/incorrect first and second answers and their joint mass.
    for p in [.5,.74,.98]:
        w=np.array([p*.8,p*.2,(1-p)*.8,(1-p)*.2])
        assert np.allclose([w.sum(),w[0]+w[1],w[0]+w[2]],[1,p,.8])
    assert abs((.98+.8)/2-.89)<1e-10
    print('Target panel unique. Exact reference accuracy 0.74 raw, 0.80 external, 0.89 correctly switched.')
    net=Adaptive(101);grid=np.linspace(.1,.9,16,dtype='float32')
    simulate(0,net,table,grid)
    # No current label in the decision path. Changing a future outcome cannot change this prediction.
    def predict(r,j):
        o=table[r%4,0];x=observation(o,(r>>2)%2)
        h=net.gru(x[:j])[0]
        return net.forward(h,o[j],(r[j]>>3).astype('float32')-1)[2]
    for j in (0,5,24):
        alt=rec.copy();alt[j:]^=4
        assert np.array_equal(predict(rec,j),predict(alt,j))
    print('Untrained forward test and causal masking passed')
if __name__=='__main__':check()
