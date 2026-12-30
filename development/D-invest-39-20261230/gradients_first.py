"""Exploratory directional gradient accounting. No update, no new training."""
from model import *
def main():
    check();out=[];peak=0;err=0;pos=0
    for a,s in itertools.product(('Read','Free'),SEEDS):
        f=read('fit'+a+str(s));r=rng(2,s)
        for t0 in range(480):
            u=r.random((12,128))
            if t0%20:continue
            w=restore(a,f['path'][t0//20]);V,c,U,b,W=w
            ctx,_,_,forced,_=world(t0+1,'Free' if a=='Free' else 'Conflict')
            ids,first=codes(3,t0+1,128);key=tags(ids,'old')
            which=np.where(ctx,first,1-first);key0=key[np.arange(128),which]
            slotkey=key[:,0]-key[:,1]
            score=(key0@W*slotkey).sum(-1)
            slope=(key0*slotkey).sum(-1)
            assert (abs(slope)==4).all()
            code=f['selected'][t0];act=code%4;ret=np.where(code<4,-1.,1.)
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
            def objective_c(dc):return objective(path(dc)[0],act,adv,ret,mask)[0][0]
            slope_est=(objective_c(-1e-5)-objective_c(1e-5))/2e-5
            peak=max(peak,abs(slope_est-total.mean()*total.size/mask.sum()))
            pos+=code.size
            for phase,times in [('all',slice(None)),('0-5',slice(6)),('6-8',slice(6,9)),('9-11',slice(9,12))]:
                values=[v[times][mask[times]].sum()/mask.sum() for v in (actor,critic,entropy,total)]
                out.append(dict(arm=a,seed=s,step=t0,phase=phase,actor=values[0],critic=values[1],entropy=values[2],sum=values[3]))
    assert peak<1e-7
    print('positions',pos,'maximum absolute error',peak)
    write('direction',out)
    for a in ('Read','Free'):
        print(a)
        for left,right in [(0,80),(80,160),(160,480),(0,480)]:
            v=[r for r in out if r['arm']==a and left<=r['step']<right and r['phase']=='all']
            print(left,right,len(v),[round(np.mean([r[n] for r in v]),6) for n in ('actor','critic','entropy','sum')])
        for t in range(0,481,20):
            y=[float(r['mean']) for r in rows('reading') if r['arm']==a and r['lex']=='old' and int(r['step'])==t]
            print(t,round(np.mean(y),5),round(min(y),5),round(max(y),5))
if __name__=='__main__':main()
