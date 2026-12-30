"""Exploratory analysis of purchase timing and choice on frozen tapes."""
from analyze import avg
from test35 import *
def selected(x,a):return np.take_along_axis(x,a[...,None],-1)[...,0]
def rotate(pay,buy):
    at=np.zeros(buy.shape[1:],dtype='i1');z=[]
    for i,now in enumerate(buy):
        action=np.where(now,at,3)
        at=(at+(now&(selected(pay[i],action)<0)))%3
        z.append(action)
    return np.stack(z)
def main():
    timings=[];detail=[];candidate=[];raw=[]
    for b in BLOCKS:
        t=read('tape%d'%b);rb=[]
        for name in PANELS:
            d=read('%s%d'%(name,b))
            p,m,y,a,live=environment(t,name)
            tau,_,_,_=schedule(t,name)
            expected=np.where((m==1)&(a[...,None]==0),np.array([-1,-1,-1,0]),y)/10.
            actual=y/10
            def summary(real,ev,correct,paid):
                def mean(z):
                    after=(np.arange(T)[:,None]>=tau)
                    return ((z[:,:,1:]*after[:,None,None,:]).sum(0)/after.sum(0)).mean()
                z=correct[-16:,:,1:];purchase=paid[-16:,:,1:]
                return dict(actual=mean(real),expected=mean(ev),late_live=z.mean(),late_buy=purchase.mean(),
                            live_count=z.sum(),buy_count=purchase.sum())
            def compare(act):
                return summary(selected(actual,act),selected(expected,act),act==live,act!=3)
            for x0,x1 in itertools.product(range(4),repeat=2):
                act=np.where(p==0,x0,x1)
                candidate.append(dict(panel=name,block=b,p0=x0,p1=x1,**compare(act)))
            by_p=rotate(y,p==1);extra=[by_p]
            for i,seed in enumerate(SEEDS):
                meta=dict(panel=name,block=b,seed=seed)
                native=d['selected'][0,i]%4;buy=native!=3
                for mask in ['all','stable','late','stable_late']:
                    ix=dict(all=np.s_[:,:,:,:],stable=np.s_[:,:,:1,:],late=np.s_[-16:,:,1:,:],stable_late=np.s_[-16:,:,:1,:])[mask]
                    for prior in (0,1):
                        valid=p[ix]==prior
                        k=buy[ix]&valid
                        timings.append(dict(**meta,scope=mask,prior=prior,n=int(valid.sum()),paid=int(k.sum()),
                            direct=int((k&(live[ix]==native[ix])).sum()),mismatch=int(((buy[ix]!=prior)&valid).sum()),
                            port0=int(((native[ix]==0)&valid).sum()),port1=int(((native[ix]==1)&valid).sum()),
                            port2=int(((native[ix]==2)&valid).sum())))
                cyc=rotate(y,buy)
                assert np.array_equal(cyc!=3,buy)
                extra.append(cyc)
                for meth,act in [('native',native),('paid_cycle',cyc),('forecast_cycle',by_p),('D34',d['selected'][1,i]%4)]:
                    detail.append(dict(**meta,method=meth,**compare(act)))
                draw=lambda x:np.where(buy,x[...,:3].mean(-1),x[...,3])
                detail.append(dict(**meta,method='paid_uniform',**summary(draw(actual),draw(expected),buy/3,buy)))
            rb.append(np.stack(extra))
        raw.append(np.stack(rb));print(b,flush=True)
    save('paid_cycle',actions=np.array(raw,dtype='i1'))
    cols=['n','paid','direct','mismatch','port0','port1','port2']
    def sum_counts(keys):
        from collections import Counter
        g={}
        for r in timings:
            k=tuple(r[j] for j in keys)
            g.setdefault(k,Counter()).update({j:r[j] for j in cols})
        return [dict(zip(keys,k),**dict(v)) for k,v in g.items()]
    for tag,data in [('purchases',timings),('purchase_counts',sum_counts(['panel','scope','prior'])),
               ('purchase_seed',sum_counts(['panel','seed','scope','prior'])),('policies',detail),
               ('policy_means',avg(detail,['panel','method'])),('policy_seed',avg(detail,['panel','method','seed'])),
               ('reactive',candidate),('reactive_means',avg(candidate,['panel','p0','p1']))]:
        write(tag,data)
    ref={(r['panel'],int(r['block']),int(r['seed']),r['method']):r for r in rows('profiles')}
    for r in detail:
        if r['method'] not in ('D34','native'):continue
        row=ref[r['panel'],r['block'],r['seed'],'D35' if r['method']=='native' else 'D34']
        for k in ('actual','expected','late_live'):assert abs(float(row[k])-r[k])<1e-10
    print('D34 and D35 metrics match.')
if __name__=='__main__':main()
