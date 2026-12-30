"""Numerical audit of the selective stop on saved tapes. No updates."""
from model import *
def main():
    check();out=[];peak=0;err=0;pos=0
    for a,s in itertools.product(LEARN,SEEDS):
        f=read('fit'+a+str(s));r=rng(2,s)
        for t0 in range(480):
            u=r.random((12,128))
            if t0%20:continue
            w=restore(a,f['path'][t0//20]);V,c,U,b,W=w
            ctx,_,_,forced,_=world(t0+1,'Free' if a.startswith('Free') else 'Conflict')
            ids,first=codes(3,t0+1,128);key=tags(ids,'old')
            which=np.where(ctx,first,1-first);key0=key[np.arange(128),which]
            slotkey=key[:,0]-key[:,1]
            score=(key0@W*slotkey).sum(-1)
            slope=(key0*slotkey).sum(-1)
            assert (abs(slope)==4).all()
            code=f['selected'][t0];act=code%4;ret=np.where(code<4,1.,-1.)
            m=np.zeros((13,128,2,6))
            for t in range(12):
                m[t+1]=m[t]
                store(m[t+1],which[t],act[t],np.sign(ret[t]))
            for t in range(10,-1,-1):ret[t]+=.92*ret[t+1]
            def path(dc):
                alpha=1/(1+np.exp(-score-dc*slope))
                x=m[:-1,:,1]+alpha[...,None]*(m[:-1,:,0]-m[:-1,:,1])
                h=np.tanh(x@V+c)
                return h@U+b,h,alpha
            y,h,alpha=path(0);mask=forced<0
            draw=(u[...,None]>probs(y).cumsum(-1)[...,:2]).sum(-1)
            assert (np.where(mask,draw,forced)==act).all()
            adv=ret-y[...,3];loss,go=objective(y,act,adv,ret,mask)
            assert np.allclose(loss,f['stats'][t0,:4],atol=1e-12,rtol=0)
            dy=(((m[:-1,:,0]-m[:-1,:,1])@V)*(1-h*h)*(slope*alpha*(1-alpha))[...,None])@U
            p=probs(y);actor=((np.eye(3)[act]-p)*dy[...,:3]).sum(-1)*adv
            critic=.5*dy[...,3]*adv
            total=-(go*dy).sum(-1)*mask.sum()
            entropy=total-actor-critic
            cut=a.endswith('Cut')
            actual=total-critic*mask if cut else total
            def objective_c(dc):
                changed=path(dc)[0]
                if cut:changed[...,3]=y[...,3]
                return objective(changed,act,adv,ret,mask)[0][0]
            hist=[]
            for t in range(12):
                z,head,info,mass=forward(a,w,m[t],key,key0[t],None)
                hist.append(info)
            full=backward(a.removesuffix('Cut'),w,hist,go)
            blocked=backward(a.removesuffix('Cut')+'Cut',w,hist,go)
            assert np.array_equal(full[:-16],blocked[:-16])
            assert abs(np.linalg.norm(blocked if cut else full)-f['stats'][t0,4])<1e-10
            for grad,expect in [(full,total),(blocked,total-critic*mask)]:
                discrepancy=abs(-grad[-16:].reshape(4,4).trace()-expect.sum()/mask.sum())
                err=max(err,discrepancy)

            slope_est=(objective_c(-1e-5)-objective_c(1e-5))/2e-5
            peak=max(peak,abs(slope_est-actual.mean()*actual.size/mask.sum()))
            pos+=code.size
            for phase,times in [('all',slice(None)),('0-5',slice(6)),('6-8',slice(6,9)),('9-11',slice(9,12))]:
                values=[v[times][mask[times]].sum()/mask.sum() for v in (actor,critic,entropy,total,actual)]
                out.append(dict(arm=a,seed=s,step=t0,phase=phase,actor=values[0],critic=values[1],entropy=values[2],full=values[3],used=values[4]))
    print('maximum directional derivative discrepancy versus analytic form',err)
    assert peak<1e-7 and err<1e-10
    print('positions',pos,'maximum absolute error',peak)
    write('direction',out)
if __name__=='__main__':main()
