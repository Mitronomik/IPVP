"""Rescore persisted networks one history at a time in float64. No imports from src."""
from pathlib import Path
import itertools,zipfile,io,json
import numpy as np
B=(0,1)
def array(z,k):
    return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def sig(u):return 1/(1+np.exp(-u))
def cell(p,h,x,y):
    i=np.array([x,y],float)
    z,r=np.split(sig(i@p['W'][:2]+h@p['W'][2:]+p['b']),2)
    return z*h+(1-z)*np.tanh(i@p['U'][:2]+(r*h)@p['U'][2:]+p['u'])
def value(p,h,k,b):
    return np.tanh(h@p['F']+p['f'])@p[k]+p[b]
def rescore(p,task,role,method):
    k=task=='K';blind=role=='lamps'
    fee=.015 if k else .03
    success=correct=charge=oppose=mass=0.
    abs_error=0.
    for a,y,E in itertools.product(B,B,B):
        h=cell(p,np.zeros(16),0 if blind else 2*a-1,0)
        h=cell(p,h,0,2*y-1)
        h=cell(p,h,0 if k or blind else 2*E-1,0)
        q=sig(value(p,h,'R','t'))-[fee,fee,0]
        if method=='chosen':options=np.flatnonzero(q==max(q))
        elif method=='forced':options=B
        elif method=='copy':options=[E]
        elif method=='oppose':options=[1-E]
        else:options=[2]
        for j in options:
            for z in (B if j!=2 else [0]):
                v=cell(p,h,0 if blind or j==2 else 2*j-1,0)
                v=cell(p,v,0,0 if j==2 else 2*z-1)
                reserve,trust=sig(value(p,v,'V','v'))
                u=.5 if trust==reserve else float(trust>reserve)
                joint=[]
                for mode in B:
                    hit=.85 if not k else .65 if mode else .5
                    hit2=.85 if not k else .95 if mode else .5
                    ref=j if mode else E
                    weight=(hit if a==y else 1-hit)/(8*len(options))
                    if j!=2:weight*=hit2 if ref==z else 1-hit2
                    joint.append(weight)
                w=sum(joint)
                m=joint[1]/w
                expected=u*(.1+.8*m)+(1-u)*.5
                abs_error+=w*abs(expected-(u*trust+(1-u)*reserve))
                mass+=w
                charge+=w*int(j!=2)
                oppose+=w*int(j==1-E)
                success+=w*expected
                correct+=joint[0]*(1-u)+joint[1]*u
    assert abs(mass-1)<1e-10
    ans=dict(success=success,utility=success-fee*charge,inferred=correct,probe=charge)
    if not k:ans['oppose']=oppose
    return ans,abs_error

def validate_receipt(z,m):
    r=array(z,'world/receipt')
    assert r.shape==(2400,256) and r.dtype==np.uint8 and np.max(r)<32
    bit=lambda a,b: (a>>b)&1
    assert np.array_equal(bit(r,1)^bit(r,2),bit(r,0))
    x=array(z,'active_log');v=array(z,'random_log')
    assert np.array_equal(x&7,v&7)
    for tape in x,v:
        assert tape.shape==r.shape and tape.dtype==r.dtype
        act=(tape>>3)&3
        assert np.max(act)==2
        y=np.where(act==0,bit(r,1),np.where(act==1,bit(r,2),0))
        w=np.where(bit(tape,6),bit(r,4),bit(r,3))
        assert np.array_equal(y,bit(tape,5)) and np.array_equal(w,bit(tape,7))
        if m['task']=='K':assert not bit(tape,2).any()
    return int(r.size),int(bit(r,0).sum())

def main():
    errors=[];totals={'K':[0,0],'D':[0,0]}
    cases=[]
    for f in sorted(Path('artifacts').glob('*.zip')):
        with zipfile.ZipFile(f) as z:
            assert z.testzip() is None
            m=json.loads(z.read('metadata.json'));task=m['task']
            assert m['seed']==(3100000 if task=='K' else 3200000)+101*m['index']
            n,control=validate_receipt(z,m)
            totals[task][0]+=n;totals[task][1]+=control
            for role in ['active','replay','external','lamps']:
                p={k:array(z,role+'/weights/'+k).astype(float) for k in 'W b U u F f R t V v'.split()}
                assert all(np.isfinite(v).all() for v in p.values())
                d=m['metrics'][role]
                err=[];cal={}
                for rule in (['forced','chosen','skip'] if task=='K' else ['forced','chosen','skip','copy','oppose']):
                    ans,mae=rescore(p,task,role,rule)
                    err.extend(abs(d[rule][k]-v) for k,v in ans.items())
                    cal[rule]=mae
                    if (task=='D' and rule in ('copy','skip')) or (task=='K' and rule=='forced' and role=='lamps'):
                        assert abs(ans['inferred']-.5)<1e-10
                print(f.stem,role,'max_error',max(err),'choice_forecast_MAE',cal['chosen'])
                errors.append(max(err));cases.append((task,m['index'],role))
    assert len(set(cases))==len(errors)==80
    print('world receipts: total and lamp would change under opposite command',totals)
    print('models',len(errors),'max discrepancy',max(errors))
    assert max(errors)<1e-5
if __name__=='__main__':main()
