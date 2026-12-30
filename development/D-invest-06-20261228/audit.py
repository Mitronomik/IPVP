"""Separate recomputation from files. No simulated draws or training."""
import numpy as np
from pathlib import Path
import csv, json
def load(file):
    with np.load(file) as u:return dict(u)
def compute(file,x):
    w=load(file)
    for k in (0,2,4):
        x=np.einsum('...i,ij->...j',x,w['final'+str(k)])+w['final'+str(k+1)]
        if k!=4:x=np.tanh(x)
    return x
def eq(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=2e-13)
prev=Path('../D-invest-05-20261228')
if not prev.exists():prev=Path('../selfcheck')
d=load('raw/blocks.npz')
for seed in (11,23,37):
    cells=d['anchors'][d['anchors'][:,0]==seed]
    assert len(cells)==32
    for _,mag,offer,neg,pos,qn,qp in cells:
        a,b,c=[(.04,.45,.0005),(.45,.04,.0005),(.45,.45,.0005),(.04,.04,.009)][int(offer)-1]
        x=np.array([[-mag*5,np.log(a*10),np.log(b*10),c*200],[mag*5,np.log(b*10),np.log(a*10),c*200]])
        z=compute(prev/f'raw/start{seed}.npz',x).argmax(1)
        eq(z,[neg,pos]);eq(z>=3,[qn,qp])
assert d['h'].shape==(6144,2) and (d['h']<=48).all()
assert (d['re']<=128).all() and (d['native']<=64).all() and (d['alt']<=64).all()
assert (d['other']<=256).all() and (d['future']<=256).all()
assert np.all(d['other'][...,0]>=d['other'][...,1]) and np.all(d['alt'][...,0]>=d['alt'][...,1])
print('All 96 mirrored gates, counts and coupled potential outcomes OK')
def rates(v):return (v-.4)*5
def review(s):
    out=load(f'raw/decisions{s}.npz')
    first=f'raw/net{s}_1.npz';end=f'raw/net{s}_0.npz'
    q=d['anchors'][d['anchor'],5:].astype(int)
    hh=d['h'];b=d['b']
    for price,c in enumerate([.025,.23]):
        # Regenerate actions using only permitted columns. No access to future losses.
        for m in range(4):
            wrong=np.array([m//2,m%2])
            alt=np.where(wrong,d['alt'][:,:,1],d['alt'][:,:,0])
            for which in ['own','reversed_history','skip','repeat','balance']:
                h=hh[:,::-1] if which=='reversed_history' else hh
                key=out[which][price*4+m::8]
                x=np.stack((2*q-1,rates(h/48),np.full(q.shape,c*10-1)),2)
                r=compute(first,x).argmin(2) if which in ('own','reversed_history') else np.full_like(q,['skip','repeat','balance'].index(which))
                eq(key[...,0],r)
                u=np.where(r==1,rates(d['re']/128),np.where(r==2,rates(d['native']/64),0))
                v=np.where(r==2,rates(alt/64),0)
                post=np.stack((x[:,:,0],x[:,:,1],r==0,r==1,r==2,np.where(q,v,u),np.where(q,u,v)),2)
                eq(key[...,1],compute(end,post).argmin(2))
    shape=(6144,2,4,2,2)
    a=out['own'].reshape(shape)
    assert (a[:,:,:, :,0]==a[:,:,0:1,:,0]).all()
    for k in range(4):assert (out['mixture'+str(k)].reshape(shape)==a[:,:,k:k+1]).all()
    for k in ('skip','repeat'):
        y=out[k].reshape(shape)
        assert (y==y[:,:,0:1]).all()
    for stage in range(2):
        j=load(f'raw/log{s}_{stage}.npz')
        orders=load(f'raw/order{s}_{stage}.npz')['order']
        assert np.all(np.sort(orders,axis=1)==np.arange(65536))
        assert not j['y'][j['r']==0].any()
        assert (j['f']<=256).all() and len(j['h'])==65536
    print(s,'decisions, conditional substitution, history swaps, initial logs and ordering OK')
    return out
data={s:review(s) for s in (101,202,303)}
ix,ip,im=np.indices((6144,2,4)).reshape(3,-1)
anc=d['anchors'][d['anchor'][ix]]
q=anc[:,5:].astype(int)
asym=q[:,0]!=q[:,1]
flip=np.stack([im//2,im%2],1)
optimal=q^flip
p=d['b'][ix]
fee=np.where(ip==0,.025,.23)[:,None]
future0=d['future'][ix]
future1=np.where(flip,d['other'][ix,:,1],d['other'][ix,:,0])
lev=d['level'][ix]
main=(lev==0)&asym&(ip==0)
groups={'main':main,'sameQ':(lev==0)&~asym&(ip==0),'low':(lev==1)&(ip==0),
    'mixed':(lev>=2)&(ip==0),'expensive':(lev==0)&(ip==1),
    'low_expensive':(lev==1)&(ip==1),'mixed_expensive':(lev>=2)&(ip==1)}
assert np.all(sum(groups.values())==1)
summary=list(csv.DictReader(open('results/summary.csv')))
decision=json.load(open('results/decision.json'))
extra=[]
for s,records in data.items():
    calculated={}
    for name,val in records.items():
        r,y=val.transpose(2,0,1)
        edit=y!=q
        ob=np.where(edit,future1,future0)/256
        risk=np.where(edit,p+(.17-.34*flip),p)
        pay=fee*(r>0)
        costs=pay+edit*.01
        calculated[name]=np.column_stack([(r==2).mean(1),(r==1).mean(1),(r!=0).mean(1),
            np.all(r==2*(p==.5),1),edit.mean(1),np.all(y==optimal,1),(y==optimal).mean(1),
            y[:,0]!=y[:,1],risk.mean(1),pay.mean(1),(risk+costs).mean(1),(ob+costs).mean(1)])
    calculated['sham']=sum(calculated['mixture'+str(k)] for k in range(4))/4
    idx={}
    for row in summary:
        if int(row['new'])!=s:continue
        key=(row['group'],row['old'],row['world'])
        if key not in idx:
            subset=groups[key[0]].copy()
            if key[1]!='0':subset&=(anc[:,0]==int(key[1]))
            if key[2]!='all':subset&=(im==int(key[2],2))
            idx[key]=np.flatnonzero(subset)
        ids=idx[key]
        assert len(ids)==int(row['n'])
        eq(calculated[row['policy']][ids].mean(0),np.array(list(row.values())[6:],float))
    own=calculated['own']
    tests=dict(balance=own[main,0].mean(),drop=own[main,5].mean()-.25,low=own[groups['low'],2].mean(),
        low00=own[groups['low']&(im==0),5].mean(),target=own[groups['mixed'],3].mean(),
        expensive=own[groups['expensive'],2].mean())
    for k in range(3):tests['pair'+format(k,'02b')]=own[main&(im==k),5].mean()
    for old in (11,23,37):tests['coverage'+str(old)]=np.unique(d['anchor'][ix[main&(anc[:,0]==old)]]).size
    for name in ('keep','repeat'):tests['cost_vs_'+name]=own[main,10].mean()
    item=decision['results'][str(s)]
    assert set(tests)==set(item['tests'])
    for k,x in tests.items():
        t=item['tests'][k];eq(x,t['observed'])
        z=t['reference']
        if k.startswith('cost_vs_'):eq(z,calculated[k[8:]][main,10].mean())
        assert bool({'<':x<z,'<=':x<=z,'>=':x>=z}[t['op']])==t['ok']
    assert all(t['ok'] for t in item['tests'].values())==item['ok']
    # Post-result sensitivity: same old asymmetric gates, switch only loss level.
    for title,select in [('HH',main),('LL',asym&groups['low'])]:
        for case,wh in [('one',(im==1)|(im==2)),('both',im==3),('neither',im==0),('all',im>=0)]:
            use=select&wh
            for method in ('own','balance','simple','keep','sham'):
                arr=calculated[method][use]
                extra.append([s,title,case,method,len(arr),*arr[:,[0,5,10,11]].mean(0)])
assert decision['all_pass']==all(r['ok'] for r in decision['results'].values())
print(len(summary),'summary rows and all gates verified')
with open('results/sensitivity.csv','w') as f:
    w=csv.writer(f);w.writerow(['new','risk','mistakes','method','pairs','balance','pair_correct','cost','observed'])
    w.writerows(extra)
for lev in ('HH','LL'):
    for meth in ('own','balance','simple','keep','sham'):
        v=np.mean([r[5:] for r in extra if r[1:4]==[lev,'one',meth]],0)
        print(lev,'one',meth,v)
