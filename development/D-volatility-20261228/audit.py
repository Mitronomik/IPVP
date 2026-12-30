"""Recompute forecasts, timing, masks and decisions without the production simulator."""
import numpy as np,json
from pathlib import Path
def data(k):
    with np.load(Path('raw')/(k+'.npz')) as file:return dict(file)
def equal(x,y):
    np.testing.assert_allclose(x,y,atol=2e-12,rtol=0)
def params(s,old=False):
    key=f'reference/weights_{s}_0.npz' if old else f'raw/weights_{s}.npz'
    with np.load(key) as f:
        assert np.isfinite(f['log']).all() and f['qlog'].shape==(7680,2)
        return [f['final'+str(i)] for i in range(6)],[f['q'+str(i)][11] for i in range(4)]
def sig(x):return np.exp(-np.logaddexp(0,-x))
def update(x,h,w):
    g,b,c,d,_,_=w
    gates=sig(x@g[:2]+h@g[2:]+b)
    z,r=np.split(gates,2,axis=1)
    n=np.tanh(x@c[:2]+(h*r)@c[2:]+d)
    return z*n+(1-z)*h
def replay(w,q,a,answer,buy,force_steps):
    x=np.zeros((len(a),2));x[:,0]=np.where(a,1.,-1.)
    h=update(x,np.zeros((len(a),16)),w)
    x[:,0]=0
    history=[];ps=[]
    for t in range(len(buy)):
        v=np.tanh(h@q[0]+q[1])@q[2]+q[3]
        if t>=force_steps:assert np.array_equal(v.argmin(1)==1,buy[t])
        x[:,1]=np.where(buy[t],np.where(answer[t],1.,-1.),0.)
        h=update(x,h,w)
        ps.append(sig(h@w[4]+w[5]))
        history.append(v)
    return np.array(ps),np.array(history)
def run():
    decision=json.load(open('results/decision.json'))
    g=(.5-25/98+.5-25/98*.82**8)/2
    for k in ('paired','ramp'):
        p=data(k)
        rate=p['rate']
        T,K=rate.shape
        a=p['a'].copy()
        roll,check,goal,m=[np.repeat(data(f'{k}_random{i}')['u'],K,axis=1) for i in range(4)]
        equal(p['common'],m<.25)
        if K==2:
            equal(a[::2],a[1::2])
            equal(rate,np.repeat([[0,.09],[.09,0],[0,.09]],128,axis=0))
        else:
            equal(rate.ravel(),np.r_[np.zeros(96),np.full(96,.02),np.linspace(.02,.14,96),np.full(96,.5),np.zeros(96)])
        for t in range(T):
            a^=roll[t]<np.tile(rate[t],384)
            equal(p['leader'][t],a)
            equal(p['target'][t],goal[t]<(1+5*a)/7)
            equal(p['audit'][t],check[t]<(1+5*a)/7)
        for s in (11,23,37):
            stem=f'{k}_{s}'
            plans=data(stem+'_buy')
            assert plans['period'].sum()==plans['native'].sum()
            assert np.ptp(plans['period'].sum(0))<=1
            if K==2:
                equal(plans['common'],p['common'])
                equal(plans['replay'],plans['old'])
                equal(plans['yoked'],np.roll(plans['native'],1,1))
            pred={};cost={}
            for name,b in plans.items():
                w,q=params(s,name=='old')
                scores,values=replay(w,q,p['a'],p['audit'],b,0 if name in ('native','old') else T)
                equal(scores[:,:,0],data(stem+'_'+name+'_y')['x'])
                if name!='old':equal(scores[:,:,1],data(stem+'_'+name+'_g')['x'])
                if name=='native':
                    equal(values[:,:,0],data(stem+'_skip')['x'])
                    equal(values[:,:,1],data(stem+'_pay')['x'])
                cost[name]=np.mean((scores[:,:,0]-p['target'])**2+b*.10)
                pred[name]=scores
            if K==2:
                idx=np.arange(384)%128
                use=(idx>=64)&(idx<120)
                d=decision[str(s)]
                diffs=[]
                for name in ('native','common'):
                    scores=pred[name][:,:,1].reshape(T,384,2).mean(axis=1)
                    for j in range(3):
                        part=scores[use&(np.arange(T)//128==j)].mean(axis=0)
                        diffs.append(part[1-j%2]-part[j%2])
                mismatch=(p['target'][:-8]!=p['target'][8:])[use[:-8]]
                actual=pred['native'][use,:,1]
                gain=np.mean((g-mismatch)**2-(actual-mismatch)**2)
                freq=plans['native'][use].reshape(3,56,384,2).mean((1,2))
                shifts=np.array([freq[1]-freq[0],freq[1]-freq[2]]).T*np.array([[1],[-1]])
                wins=np.array([cost[n]-cost['native'] for n in ('period','old')])
                equal(d['g_differences'],diffs);equal(d['score_gain'],gain)
                equal(d['frequency_differences'],shifts.ravel());equal(d['win_vs_timer_old'],wins)
                assert d['distinguish']==(min(diffs)>.04 and gain>0)
                assert d['adapt']==(shifts.min()>=.05)
                assert d['benefit']==(wins.min()>.002)
                z=data(f'order_{s}')
                equal(z['answer'][24:],np.repeat(z['a'][None],20,0))
                equal(z['answer'][:24].sum(0),[12]*4)
                assert z['buy'][:32].all()
                pp,qq=replay(*params(s),z['a'],z['answer'],z['buy'],32)
                equal(pp,z['pred']);equal(qq,z['q'])
            print(k,s,'OK',len(plans),'policies',T,'steps',len(a),'streams',flush=True)
if __name__=='__main__':run()
