from link34 import *
from agent import flat,init,restore,rng,rollout
def fit(seed):
    eligible=old('train_pool')['eligible']
    r=rng(3,seed);v=flat(init(seed));mom=0;var=0;stats=[];log=[];path=[v.copy()]
    assert np.array_equal(v,old('fit%d'%seed)['path'][0])
    perms=[]
    for j in range(1,481):
        world,ids=rotated(j,eligible)
        perms.append(ids)
        g,cost,z,ret=rollout(restore(v),world,r)
        norm=np.linalg.norm(g);g/=max(1.,norm)
        mom=.9*mom+.1*g;var=.999*var+.001*g*g
        v-=.003*(mom/(1-.9**j))/(np.sqrt(var/(1-.999**j))+1e-8)
        stats.append([*cost,norm,ret]);log.append(z)
        assert np.isfinite(v).all()
        if j%20==0:path.append(v.copy())
        if j%120==0:
            save('log%d_%d'%(seed,j),selected=np.stack(log));log=[]
            print(j,seed,np.mean(stats[-120:],axis=0),flush=True)
    save('fit%d'%seed,path=np.array(path),stats=np.array(stats),permutations=np.stack(perms))
if __name__=='__main__':
    if len(sys.argv)==1:base.gradcheck()
    else:fit(int(sys.argv[1]))
