import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bench import *
def check():
    rng=np.random.default_rng(952001)
    net=Brain(18,'float64');plan=Planner(190,'float64')
    err=[]
    for obj,args in [(net,(passive(rng,27,8),)),(plan,(rng.normal(size=(17,14)),rng.random(17)))]:
        obj.loss(*args)
        grad={k:v.copy() for k,v in obj.g.items()}
        for k in grad:
            old=obj.p[k].copy()
            for j in range(2):
                vec=rng.normal(size=old.shape);vec/=np.linalg.norm(vec)
                obj.p[k]=old+1.e-5*vec
                a=obj.loss(*args)
                obj.p[k]=old-1.e-5*vec
                b=obj.loss(*args)
                obj.p[k]=old
                err.append(abs((a-b)/2.e-5-np.sum(grad[k]*vec)))
    print(len(err),'directional derivatives, largest error',max(err))
    assert max(err)<1.e-6
    for a in range(16):
        for b in range(16):
            supports=[]
            for s in (0,1):
                y=readout(np.arange(16),s,a)
                assert y.sum()==8
                z=readout(np.arange(16),s,b)
                supports.append(np.bincount(y+2*z,minlength=4))
            if correct(a,b):assert not (supports[0]*supports[1]).any()
            else:assert np.array_equal(*supports)
    rec=passive(rng,20000,8)
    assert (((rec[4]-4)%16//8)==((rec[5]-4)%16//8)).all()
    for i in range(21):
        e=menu(seed_for(i))
        a,b=join(e['left'],e['right'])
        assert ((a//8)!=(b//8)).all() and (correct(a,b).sum(1)==1).all()
        assert not correct(*join(e['left'],e['blocked'])).any()
        assert e['sign'].sum()==W//2
    print('All 256 pairs of commands, both laws and 16 backgrounds enumerated. Primary and null menus checked.')
    plain=Brain(731);p=Planner(59)
    for i in [0,5]:
        f=experiment(i,plain,p)
        for tag in ('weak','strong'):
            for flip in (0,1):
                args=[f[tag+'/history'],f['env/left'],f['env/right'],f['env/rank']]
                a=proposal(plain,p,*args)
                for k,v in a.items():assert np.array_equal(v,f[tag+'/'+k])
        assert (f['weak/first/obs'][:,1]==255).all()
    print('Untrained diagnostic weights 731,59 only. Planning uses no output or hidden truth. Twin and passive replay checks passed.')
if __name__=='__main__':check()
