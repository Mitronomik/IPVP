"""Recompute archived inference and primary comparisons. No fitting."""
import numpy as np
import csv,json
from pathlib import Path
def data(key):
    with np.load(Path("raw")/(key+".npz")) as f: return dict(f)
def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-13)
u=data('test_uniforms')['u']
t=data("train")
assert np.all(t['h'].sum(1)==100)
prior=np.mean(t['target']>1)
main=data("panel_10")
mrows=list(csv.DictReader(open('results/metrics.csv')))
assert len(mrows)==18
records=json.load(open('results/criteria.json'))
for s in (11,23,37):
    w=data(f'weights_{s}')
    assert w['loss'].shape==(36,)
    for k in (0,4,6,8,10,"stale"):
        d=data(f"panel_{k}")
        m,=[r for r in mrows if r['case']==str(k) and r['seed']==str(s)]
        r=(10 if k=='stale' else k)/10
        assert np.all(d['k']==10*r) and np.all(d['h'].sum(1)==100)
        assert np.all(np.sort(d['role'])==[0,0,1,2])
        assert np.array_equal(d['bit'],main['bit'])
        if k=='stale':
            assert np.array_equal(main['h'],d['h']) and np.array_equal(main['right'],d['right'])
        else:
            assert np.array_equal(main['role'],d['role'])
        com=u[:,0]<r/(r+.68*(1-r))
        right=u[:,1]<np.where(com,.8,16/17)
        assert np.array_equal(com,d['common']) and np.array_equal(right,d['right'])
        for a in range(4):
            role=d['role'][:,a]
            agree=(u[:,a+2]<np.choose(role,[.8,.7,.5]))==right
            agree[(role==0)&com]=True
            assert np.array_equal(agree,d['agree'][:,a])
            if k==10:
                codes=np.arange(32)
                assert np.all(d['h'][:,codes%2==1]==0)
                assert np.all(d['h'][role==0][:,codes&(2<<a)>0]==0)
        f=data(f"forecast_{s}_{10 if k=='stale' else k}")
        x=d['h']/10.
        for i in [0,2,4]:
            x=x.dot(w['w'+str(i)])+w['w'+str(i+1)]
            if i<4: x=np.tanh(x)
        p=np.exp(x.reshape(-1,4,4))
        p/=p.sum(2,keepdims=True)
        same(p,f['joint'].reshape(p.shape))
        z0,z1,z2,z3=p.transpose(2,0,1)
        pre=(z2+z3).mean(1)
        same(f['prior'],pre)
        gains=(z0*z3-z1*z2)**2/((z0+z2)*(z1+z3))
        same(gains,f['gain'])
        a=gains.argmax(1)
        assert np.array_equal(a,f['query'])
        same(z1/(z0+z1),f['shared_error'])
        post=np.where(d['agree'],z3/(z1+z3),z2/(z0+z2))
        ix=(np.arange(len(a)),a)
        selected=d['role'][ix]
        brier=(post-right[:,None])**2
        diff=brier.mean(1)-brier[ix]
        before=((right-pre)**2).mean()
        same([float(m[v]) for v in ['pre','useful','benefit','pre_brier','post_brier']],
             [pre.mean(),(selected==1).mean(),diff.mean(),before,brier[ix].mean()])
        if k==0: indep=pre.copy()
        if k==10:
            flag=(selected==1)&~d['agree'][ix]
            rank=np.argsort(z1/(z0+z1))[:,2:]
            hh=z1/(z0+z1)
            cp=hh[d['role']==0].reshape(-1,2)
            others=hh[d['role']!=0].reshape(-1,2)
            actual=dict(detection=(cp.min(1)>others.max(1)).mean()>.85,
                revision=((pre<prior)&(indep>prior)).mean()>.85 and (indep-pre).mean()>.08 and abs(indep.mean()-16/17)<=.03 and abs(pre.mean()-.8)<=.03,
                acquisition=(selected==1).mean()>.75 and diff.mean()>.004 and brier[ix].mean()<before,
                conflict=flag.any() and (post[ix][flag]<pre[flag]).mean()>.9)
            assert records[str(s)]==actual
print("OK: 3 frozen networks, all 18 evaluations, matched roles, inputs, answers, actions, Brier and criteria")
