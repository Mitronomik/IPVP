"""Recompute the recurrent paths from saved parameters using a separate implementation."""
import numpy as np
import csv,json
def file(k):
    with np.load('raw/'+k+'.npz') as z:return dict(z)
def equal(x,y):
    np.testing.assert_allclose(x,y,atol=2e-12,rtol=0)
uniforms=file("uniforms")
echo=np.concatenate([file(f'uniform_echo_{i}')['x'] for i in range(4)])
base=file("test_stable")
n=len(base['u'])
post=np.arange(40)[:,None]>=base['u']
assert n==2048 and base['u'].min()==10 and base['u'].max()==25
for step in range(200,1201,200):
    b=file(f'train_{step}')
    assert b['code'].shape==(200,40,128)
    assert np.all((b['code']&15)<=8) and np.all(b['start']<=4)
    changed=np.diff((b['code']>>7),axis=1)!=0
    signal=np.diff(np.unpackbits(b['echo'],axis=2),axis=1)!=0
    assert not (changed & ~signal).any()
decisions=json.load(open('results/decision.json'))
table=list(csv.DictReader(open('results/summary.csv')))
def step_net(x,h,params):
    G,g,K,k,V,v=params
    zr=1/(1+np.exp(-(np.concatenate((x,h),axis=1).dot(G)+g)))
    z=zr[:,:24]
    c=np.tanh(np.concatenate((x,h*zr[:,24:]),axis=1).dot(K)+k)
    h=(1-z)*h+z*c
    q=np.exp(h.dot(V)+v)
    return h,q/q.sum(1,keepdims=True)
for seed in (11,23,37):
    w=file('weights_'+str(seed))
    params=[w[f'w{i}'] for i in range(6)]
    assert np.isfinite(w['log']).all() and w['log'].shape==(1200,2)
    panels={}
    for key in ('stable','switch','placebo','silent','weak'):
        d=file('test_'+key)
        a=base['leader'][0] ^ (post & (key in ('switch','silent','weak')))
        e=base['echo'][0] ^ (post & (key in ('switch','placebo','weak')))
        for x in ('start','u'):equal(d[x],base[x])
        equal(a,d['leader']);equal(e,d['echo'])
        high=.7 if key=='weak' else .9
        equal(d['count'],(echo<np.where(e,high,1-high)[:,:,None]).sum(2))
        equal(d['audit'],uniforms['qa']<np.where(a,6/7,1/7))
        equal(d['target'],uniforms['qt']<np.where(a,6/7,1/7))
        paths=file(f'paths_{seed}_{key}')
        panels[key]=paths
        records=np.vstack([file(f'joint_{seed}_{key}_{i}')['q'] for i in (0,1)])
        buy=paths['buy']
        checks=dict(native=buy,never=buy&False,always=buy|True,yoked=buy[:,np.arange(n)-1])
        if key=='switch':checks['invert']=buy
        assert buy.sum()==checks['yoked'].sum()
        for policy,mask in checks.items():
            h=np.zeros((n,24))
            x=np.zeros((n,4))
            x[:,2]=(d['start'].astype(int)-2)/2
            x[:,3]=1
            for t in range(40):
                x[:,0]=(d['count'][t].astype(int)-4)/4
                h,q=step_net(x,h,params)
                A,B,C,D=q.T
                if policy=='native':
                    equal(q,records[t])
                    equal((A*D-B*C)**2/((A+B)*(C+D))>.04,mask[t])
                observed=d['audit'][t] ^ (post[t] & (policy=='invert'))
                forecast=np.where(mask[t],np.where(observed,D/(C+D),B/(A+B)),B+D)
                equal(forecast,paths[policy][t])
                x[:,1]=np.where(mask[t],np.where(observed,1,-1),0)
                x[:,2:]=0
            row,=[r for r in table if r['seed']==str(seed) and r['world']==key and r['policy']==policy and r['window']=='all']
            equal(float(row['cost']),((paths[policy]-d['target'])**2+.04*mask).mean())
    for i,j in [('switch','placebo'),('silent','stable')]:
        bi=panels[i]['buy']
        bj=panels[j]['buy']
        prior=np.cumsum(post*bi,axis=0)-post*bi==0
        equal(bi[prior],bj[prior])
        equal(panels[i]['native'][prior&~bi],panels[j]['native'][prior&~bi])
    def window(key,col,l,r):
        return panels[key][col][base['u'][None,:]+np.arange(l,r)[:,None],np.arange(n)]
    def score(key,policy):
        t=file('test_'+key)['target']
        pay={'native':panels[key]['buy'],'always':1,'yoked':np.roll(panels[key]['buy'],1,1)}[policy]
        return ((panels[key][policy]-t)**2+.04*pay).mean()
    trigger=window('switch','buy',0,3).any(0).mean()
    baseline=window('stable','buy',0,3).any(0).mean()
    def choose(key,policy):
        return ((window(key,policy,4,12)>=.5)==(base['leader'][0]^(key=='switch'))).mean()
    actual=file('test_switch')['target'][base['u'][None,:]+np.arange(12)[:,None],np.arange(n)]
    def brier(policy):return ((window('switch',policy,0,12)-actual)**2).mean()
    b=base['start'].astype(float)
    p=6**b/(6**b+6**(4-b))
    fixed=((base['target']-(1+5*p)/7)**2).mean()
    def pair(policy):return score('switch',policy)+score('placebo',policy)
    ok=dict(detection=trigger>.65 and trigger-baseline>=.4,
            response=min(choose('switch','native'),choose('placebo','native'))>.75 and choose('switch','native')-choose('switch','invert')>.35,
            forecasting=brier('never')-brier('native')>.04 and brier('yoked')-brier('native')>.01,
            economy=score('stable','native')-fixed<=.015 and pair('native')<min(pair('always'),pair('yoked')))
    assert decisions[str(seed)]==ok
    print(seed, {k:bool(v) for k,v in ok.items()})
print('OK. 3 networks, 5 regimes, 63 recurrent paths per stream. Paired observability, actions, costs and decisions verified.')
