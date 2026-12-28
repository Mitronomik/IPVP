"""Exact policy-gradient expectation, summed over latent risks. No optimal targets."""
from agent import *
import itertools,json,sys,platform
class Task:
    def __init__(self,lengths=TRAIN_H,settings=None):
        self.lengths=lengths
        self.H=max(lengths)
        if settings is None:settings=list(itertools.product(np.array(TRAIN_A)/100,(0.,.5,1.),(0.,1.)))
        self.settings=np.array(settings,float)
        self.states=table(self.H)
        self.x=features(self.settings,self.states)
        self.a=self.settings[None,:,0,None]
        self.r=self.settings[None,:,1,None]
        self.q=np.where(self.settings[None,:,2,None]==1,np.array([.1,.5])[:,None,None],.3)
        self.idx={}
        for h in range(1,self.H+1):
            ids=np.flatnonzero(self.states[:,0]==h)
            sl=slice(ids[0],ids[-1]+1)
            w,f=self.states[sl,1:].T
            # Next depth in triangle, ordered by wins.
            self.idx[h]=sl,len(ids),np.arange(len(ids))+w+f+2,np.arange(len(ids))+w+f+1
    def objective(self,par,short=False):
        z,u,v=net(self.x,par)
        p=z.reshape(len(self.settings),-1)
        # Expected cost-to-go under the current policy. Neither action takes a min.
        prev=None
        objective=0.
        advantage={}
        for h in range(1,self.H+1):
            sl,n,jw,jf=self.idx[h]
            gap=self.q-self.a
            if h==1:
                base=self.a
            else:
                unch=prev[:,:,:n]
                base=self.a+unch
                gap=gap+self.r*((1-self.q)*prev[:,:,jw]+self.q*prev[:,:,jf]-unch)
            advantage[h]=self.q-self.a if short else gap
            prev=base+p[None,:,sl]*gap
            if h in self.lengths:objective+=prev[:,:,0].mean()/len(self.lengths)
        dp=np.zeros_like(p)
        mass=np.zeros((2,len(self.settings),1))
        for h in range(self.H,0,-1):
            if h in self.lengths:mass[:,:,0]+=0.5/(len(self.settings)*len(self.lengths))
            sl,n,jw,jf=self.idx[h]
            dp[:,sl]=(mass*advantage[h]).sum(0)
            if h>1:
                obs=mass*p[None,:,sl]*self.r
                nxt=np.zeros((2,len(self.settings),self.idx[h-1][1]))
                nxt[:,:,:n]=mass-obs
                nxt[:,:,jw]+=obs*(1-self.q)
                nxt[:,:,jf]+=obs*self.q
                mass=nxt
        assert abs(mass.sum()-1)<1e-10
        dz=(dp.ravel()*z*(1-z))[:,None]
        db=(dz@par[4].T)*(1-v*v)
        da=(db@par[2].T)*(1-u*u)
        return objective,[self.x.T@da,da.sum(0),u.T@db,db.sum(0),v.T@dz,dz.sum(0)]
def train():
    assert not list(RAW.iterdir())
    (RAW/'runtime.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,machine=platform.machine(),
                system=platform.system(),steps=1200),indent=2))
    t=Task()
    store('training_grid',settings=t.settings,lengths=t.lengths,states=t.states,x=t.x)
    for s in SEEDS:
        for name in ('full','short'):
            w=init(s);before=[p.copy() for p in w]
            m=[np.zeros_like(p) for p in w];v=[p.copy() for p in m]
            curve=[]
            for i in range(1,1201):
                obj,g=t.objective(w,name=='short')
                curve.append((obj,sum(float((a*a).sum()) for a in g)**.5))
                for j,d in enumerate(g):
                    m[j]=.9*m[j]+.1*d
                    v[j]=.999*v[j]+.001*d*d
                    w[j]-=.005*m[j]/(1.-.9**i)/(np.sqrt(v[j]/(1.-.999**i))+1.e-8)
            assert np.isfinite(curve).all()
            store(f'{name}_{s}',curve=curve,**{f'initial_{i}':a for i,a in enumerate(before)},**{f'final_{i}':a for i,a in enumerate(w)})
            print(s,name,len(curve),'first, last pre-update loss:',curve[0][0],curve[-1][0],flush=True)
if __name__=='__main__':train()
