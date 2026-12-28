"""Saved evidence replay. No fitting. Deliberately separate path / predictor code."""
import numpy as np
import csv,json,itertools
def data(key):
    with np.load('raw/'+key+'.npz') as f:return dict(f)
def same(x,y):np.testing.assert_allclose(x,y,atol=2e-12,rtol=0)
d=data('test_world_0')
x=d['x'].astype('i4')
assert np.all(np.diff(np.sort(x,axis=1),axis=1)>0)
assert np.all(np.bitwise_count(x[:,145:162]^x[:,162:179])==1)
assert np.all(np.bitwise_count(d['pair'])==2) and np.all(np.bitwise_count(d['four'])==4)
basebits=np.unpackbits(d['table'],axis=1)[:,:179].astype(bool)
fresh=np.unpackbits(d['fresh'],axis=1)[:,:17].astype(bool)
same(np.unpackbits(data('U_slots')['bits'],axis=1)[:,:196],np.column_stack([basebits,fresh]))
def features(a,mask):
    return 1-2*(np.bitwise_count(a&mask).astype('i2')%2)
bank=np.array([sum(2**i for i in v) for n in (1,2) for v in itertools.combinations(range(16),n)])
quad=np.array([sum(2**i for i in v) for v in itertools.combinations(range(16),4)])
def verify_bank(y,z,masks,tag):
    for i in range(0,len(y),32):
        sl=slice(i,i+32)
        h=features(x[sl,:64,None],masks)
        sums=np.einsum('ijk,ij->ik',h,y[sl,:64])
        maximum=np.abs(sums).max(1)
        win=np.argmax(abs(sums),axis=1)
        same(z[tag+'_feature'][sl],masks[win])
        coef=sums[np.arange(len(win)),win]
        same(coef,z[tag+'_sum'][sl])
        same(z[tag+'_ties'][sl],(np.abs(sums)==maximum[:,None]).sum(1))
        f=features(x[sl,64:128],masks[win,None])
        brier=(((f*(coef[:,None]/64)-y[sl,64:128])/2)**2).mean(1)
        same(brier,z[tag][sl])
worlds={}
for k in 'HNTQ':
    z=data(k+'_outcome_0')
    worlds[k]=z
    y=np.where(basebits,1,-1)
    if k in 'HQ':
        mask=d['pair' if k=='H' else 'four'][:,None]
        y=features(x,mask)*np.where(d['sign'][:,None],1,-1)
    same(z['obs'][:,0],(fresh==(y[:,128:145]>0)) if k=='N' else np.ones_like(fresh))
    same(z['obs'][:,1],y[:,145:162]==y[:,162:179])
    verify_bank(y,z,bank[:16],'base')
    verify_bank(y,z,bank,'wide')
    if k=='Q':verify_bank(y,data('quartic'),quad,'extra')
    print(k,'world and all predictors OK',flush=True)
cs=data('training_counts')
states=cs['states']
assert len(states)==4845 and cs['counts'].sum()==32768*153
index={tuple(v):i for i,v in enumerate(states)}
def verify_plan(pred,act,vals,pol):
    opt={}
    for i in range(len(states)-1,-1,-1):
        a,b,c,e=states[i]
        options=[pred[i,2],pred[i,3]+.08,-1.,-1.]
        if a+b+c+e<16:
            if pol!='noR':
                options[2]=.002+pred[i,0]*opt[a+1,b,c,e]+(1-pred[i,0])*opt[a,b+1,c,e]
            if pol!='noL':
                options[3]=.003+pred[i,1]*opt[a,b,c+1,e]+(1-pred[i,1])*opt[a,b,c,e+1]
        assert max(abs(vals[i]-options))<2e-12
        val,j=min((v,k) for k,v in enumerate(options) if v>=0)
        opt[a,b,c,e]=val
        if pol=='fixed' and a+b+c+e<16:j=2 if a+b+c+e<8 else 3
        assert j==act[i]
rows=list(csv.DictReader(open('results/summary.csv')))
decision=json.load(open('results/decision.json'))
for s in (11,23,37):
    net=data('net_'+str(s))
    v=states/16.
    for j in (0,2,4):
        v=v.dot(net['w'+str(j)])+net['w'+str(j+1)]
        v=np.tanh(v) if j<4 else np.exp(-np.logaddexp(0,-v))
    same(v,net['forecast'])
    scores={}
    for pol in ['native','noR','noL','fixed']:
        z=data(f'paths_{s}_{pol}')
        verify_plan(v,z['action'],z['values'],pol)
        same(z['U'],z['N'])
        if pol=='noR':same(z['T'],z['N'])
        if pol=='noL':same(z['H'],z['T'])
        for k,d in worlds.items():
            n=len(d['obs'])
            a=np.zeros((n,4),int)
            prev=np.ones(n,bool)
            for t,ix in enumerate(z[k].T):
                same(ix>=0,prev)
                same(states[ix[prev]],a[prev])
                act=z['action'][ix]
                for mode in range(2):
                    ids=np.flatnonzero(prev&(act==mode+2))
                    count=a[ids,2*mode:2*mode+2].sum(1)
                    obs=d['obs'][ids,mode,count].astype(int)
                    a[ids,2*mode+1-obs]+=1
                prev&=act>1
            assert not prev.any()
            end=z[k+'end']
            same(states[end],a)
            up=z['action'][end]==1
            p=v[end,0]
            total=np.where(up,d['wide']+.08,d['base'])+(a@np.array([2,2,3,3]))/1000
            row,=[r for r in rows if r['policy']==pol and r['world']==k and int(r['seed'])==s]
            same([float(row[j]) for j in ('total','expand','low','stay_high')],
                 [total.mean(),up.mean(),(p<=.6).mean(),((p>=.9)&~up).mean()])
            if pol=='native':scores[k]=(total.mean(),up.mean(),(p>=.9).mean(),(p<=.6).mean(),((p>=.9)&~up).mean())
    h,n,t=[scores[k] for k in 'HNT']
    base,wide=[np.mean([worlds[k][label] for k in 'HNT']) for label in ('base','wide')]
    cost=(h[0]+n[0]+t[0])/3
    same(decision[str(s)]['mean_loss'],cost)
    assert decision[str(s)]['separate']==(h[1]>.85 and n[1]<.1 and h[2]>.8 and n[3]>.8)
    assert decision[str(s)]['limit']==(t[4]>.7)
    assert decision[str(s)]['useful']==(min(base,wide+.08)-cost>=.02 and cost<.25)
    print(s,'forecasts, 4 plans, trajectories, fees and criteria OK',flush=True)
