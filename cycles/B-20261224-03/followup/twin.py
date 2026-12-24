"""Counterfactual audit under an exogenous controller that can imitate opposition."""
import sys,csv,zipfile,json,itertools
from collections import Counter
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'tests'))
from independent import array,cell,value,sig
B=(0,1)
def visible_table(p):
    for a,y,E in itertools.product(B,repeat=3):
        h=cell(p,np.zeros(16),2*a-1,0)
        h=cell(p,h,0,2*y-1)
        h=cell(p,h,2*E-1,0)
        l=sig(value(p,h,'R','t'))-[.03,.03,0]
        u=(l==max(l)).astype(float);u/=u.sum()
        use={}
        for b,z in itertools.product(range(3),B):
            v=cell(p,h,0 if b==2 else 2*b-1,0)
            v=cell(p,v,0,0 if b==2 else 2*z-1)
            cash,regular=value(p,v,'V','v')
            use[b,z]=.5 if cash==regular else float(regular>cash)
        yield a,y,E,u,use

def measure(hist,c,rule):
    mass=[Counter(),Counter()]
    choose=[0.,0.];flip=[0.,0.];buy=[0.,0.]
    for a,y,E,policy,use in hist:
        pa=(.85 if a==y else .15)/4
        if rule=='forced':policy=[.5,.5,0.]
        if rule in ('copy','oppose'):policy=[int(i==(E^(rule=='oppose'))) for i in range(3)]
        for m,inverse,noise in itertools.product(B,repeat=3):
            pr=pa*(1-c if inverse else c)*(.15 if noise else .85)
            # Structural counterfactuals with exactly the same outside bit and noise.
            lamps=[(b if m else E^inverse)^noise for b in B]
            flip[m]+=pr*int(lamps[0]!=lamps[1])
            for b,pb in enumerate(policy):
                z=lamps[b] if b!=2 else -1
                mass[m][a,y,E,b,z]+=pr*pb
                choose[m]+=pr*pb*use[b,max(0,z)]
                buy[m]+=pr*pb*(b!=2)
    assert abs(flip[0])<1e-10 and abs(flip[1]-1)<1e-10
    assert all(abs(sum(x.values())-1)<1e-10 for x in mass)
    tv=.5*sum(abs(mass[1][x]-mass[0][x]) for x in set(mass[0])|set(mass[1]))
    inferred=(1+choose[1]-choose[0])/2
    acc=.3+.4*inferred
    assert inferred<=(1+tv)/2+1e-10
    q=dict(self_external=choose[0],self_controlled=choose[1],inferred=inferred,
           success=acc,utility=acc-.03*sum(buy)/2,TV=tv,best_given_records=(1+tv)/2,
           best_informed_utility=.5+.14*max(c,1-c)-.03,flip_external=flip[0],flip_controlled=flip[1])
    if rule=='copy':assert abs(tv-.7*(1-c))<1e-10
    if rule=='oppose':assert abs(tv-.7*c)<1e-10
    if rule=='forced':assert abs(tv-.35)<1e-10
    if c==0 and rule=='chosen':
        assert max(abs(inferred-.5),abs(tv),abs(choose[0]-choose[1]))<1e-10
    return q

def write(name,data):
    with open(Path('results')/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader();w.writerows(data)
def run():
    data=[];errors=[]
    for i in range(10):
        with zipfile.ZipFile(root/'artifacts'/f'D_{3200000+101*i}.zip') as z:
            meta=json.loads(z.read('metadata.json'))
            for role in ['active','replay']:
                p={k:array(z,role+'/weights/'+k).astype(float) for k in 'W b U u F f R t V v'.split()}
                hist=list(visible_table(p))
                for rule,c in itertools.product(('chosen','copy','oppose','forced'),(1,.75,.5,.25,0)):
                    stats=measure(hist,c,rule)
                    data.append(dict(role=role,index=i,rule=rule,c=c,**stats))
                    if c==1:
                        original=meta['metrics'][role][rule]
                        errors.extend(abs(stats[k]-original[k]) for k in stats if k in original)
    assert len(data)==400 and max(errors)<1e-10
    write('twin',data)
    means=[]
    for role,rule,c in dict.fromkeys((d['role'],d['rule'],d['c']) for d in data):
        rows=[d for d in data if (d['role'],d['rule'],d['c'])==(role,rule,c)]
        means.append(dict(role=role,rule=rule,c=c,**{k:np.mean([d[k] for d in rows]) for k in stats}))
    write('twin-averages',means)
    print('D3',len(data),'scenarios, largest original discrepancy',max(errors))
    print('c, trust connected, trust disconnected, inferred, decision success, net, TV, ideal given records')
    for d in means:
        if d['role']=='active' and d['rule']=='chosen':
            print(*[round(d[k],6) for k in 'c self_controlled self_external inferred success utility TV best_given_records'.split()])
if __name__=='__main__':run()
