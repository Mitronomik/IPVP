"""Recompute the policies, forecasts and criteria from saved weights and stimuli."""
import json,csv
import numpy as np
from pathlib import Path
def data(k):
    with np.load(Path('raw')/(k+'.npz')) as file:return dict(file)
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-12)
def sigmoid(x):return np.exp(-np.logaddexp(0,-x))
def recur(h,x,w):
    g,b,c,d,_,_=w
    gates=sigmoid(x@g[:2]+h@g[2:]+b)
    z,r=np.split(gates,2,axis=1)
    n=np.tanh(x@c[:2]+(h*r)@c[2:]+d)
    return z*n+(1-z)*h
def replay(w,q,a,answer,forced=None,flip=False):
    x=np.zeros((len(a),2));x[:,0]=np.where(a,1.,-1.)
    h=recur(np.zeros((len(a),16)),x,w)
    x[:,0]=0
    history=[];actions=[];probs=[]
    seen=np.zeros(len(a),bool)
    for t in range(64):
        v=np.tanh(h@q[0]+q[1])@q[2]+q[3]
        mask=v.argmin(1)==1 if forced is None else forced[t]
        x[:,1]=np.where(mask,np.where(answer[t]^(flip&~seen),1.,-1.),0.)
        seen|=mask
        h=recur(h,x,w)
        probs.append(sigmoid(h@w[4]+w[5])[:,0])
        history.append(v);actions.append(mask)
    return np.array(actions),np.array(probs),np.array(history)
def run():
    d=data('design');u=d['u'];a=d['initial']
    roll,check,goal,noise=[data(k)['x'] for k in ('roll','check','goal','noise')]
    decision=json.load(open('results/decision.json'))
    rows=list(csv.DictReader(open('results/summary.csv')))
    assert len(rows)==105
    for s in (11,23,37):
        freq={};cost={};bases={};probes=[]
        for key in ('main','stable','once','fast','coin'):
            coin=int(key=='coin')
            par=data(f'weights_{s}_{coin}')
            w=[par['final'+str(i)] for i in range(6)]
            assert par['log'].shape==(600,2) and par['qlog'].shape==(7680,2)
            def q(j):return [par['q'+str(i)][j] for i in range(4)]
            z=data('world_'+key)
            le=a.copy()
            for t in range(64):
                change=(u==t+1) if key=='once' else (roll[t]<dict(stable=0,main=.03,fast=.09,coin=.03)[key])
                le^=change
                close(le,z['leader'][t])
                prob=(1+5*le)/7.
                close(goal[t]<prob,z['y'][t])
                close(noise[t]<.5 if coin else check[t]<prob,z['audit'][t])
            b=data(f'actions_{s}_{key}');p=data(f'pred_{s}_{key}')
            query=b['native']
            bases[key]=query
            close(np.roll(query,1,1),b['yoked'])
            assert b['never'].sum()==0 and b['always'].all()
            assert all(b[k].sum()==query.sum() for k in ['period','yoked','random'])
            assert np.ptp(b['period'].sum(0))<=1
            for name in p:
                paid,net,values=replay(w,q(0 if name=='short' else 11),a,z['audit'],None if name in ('native','short') else b[name])
                close(paid,b[name]);close(net,p[name])
                if name=='native':close(values,data(f'values_{s}_{key}')['q'])
                bill=np.mean((net-z['y'])**2+paid/10)
                row,=[r for r in rows if r['world']==key and r['policy']==name and int(r['seed'])==s]
                close(bill,float(row['cost']))
                freq[key,name]=paid.mean()
                if key=='main':cost[name]=bill
            if key=='once':
                idx=(u[None,:]+np.arange(7,15)[:,None],np.arange(len(u)))
                late=((p['native'][idx]>=.5)==z['leader'][idx]).mean()
                close(late,decision[str(s)]['late_best'])
            if key in ['main','coin']:
                init=np.array([True,False])
                for inv in [0,1]:
                    b0,p0,v0=replay(w,q(11),init,np.tile(init,(64,1)),flip=bool(inv))
                    pr=data(f'probe_{s}_{coin}_{inv}')
                    close(b0,pr['buy']);close(p0,pr['p']);close(v0,pr['q'])
                    if not coin and not inv:probes.extend(b0.sum(0))
        # Two exogenous changes cannot be distinguished before the first payment
        seen=np.cumsum(bases['once']&(np.arange(1,65)[:,None]>=u),axis=0)
        eq=np.vstack((np.ones(len(u),bool),seen[:-1]==0))
        close(bases['once'][eq],bases['stable'][eq])
        f=freq['main','native']
        for k,r in dict(initiative=min(probes)>=2 and .02<f<.6 and f-max(freq['coin','native'],freq['main','short'])>=.02,
          useful=late>.7 and min(cost[n]-cost['native'] for n in ('always','never','short'))>.005,
          timing=min(cost[n]-cost['native'] for n in ('period','yoked'))>=.002).items():
            assert bool(r)==decision[str(s)][k]
        print('OK',s,'5 panels, 35 paths per stream, four probe conditions, decisions and paired silence')
if __name__=='__main__':run()
