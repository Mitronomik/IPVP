"""Recompute the saved test decisions directly from the three rules, without the neural lookup or C++."""
from pathlib import Path
import numpy as np
import csv,gzip,json
def load(name):
    with np.load('raw/'+name+'.npz') as u:return dict(u)
def rows(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def cond(x,y):np.testing.assert_array_equal(x,y)
def near(x,y):
    if abs(float(x)-float(y))>1.e-12:raise AssertionError((x,y))
def store(name,col):
    with open('results/'+name+'.csv','x') as out:
        writer=csv.DictWriter(out,fieldnames=col[0]);writer.writeheader();writer.writerows(col)
z=load('episodes')
tallies=rows('summary')
delays=rows('cycle')
gains={}
sets=[]
for file in sorted(Path('raw').glob('grid_*.csv.gz')):
    with gzip.open(file,'rt') as f:sets.extend(csv.DictReader(f))
assert len(sets)==62208 and all(int(row['id'])==i for i,row in enumerate(sets))
with open('results/selection.json') as f:sel=json.load(f)
def qualified(a):
    return min(float(a[x]) for x in ('exam','train'))>0 and float(a['noise_rate'])<=.2 and all(float(a['C'+str(t)])>=.60 and float(a['F'+str(t)])<=.10 for t in (24,56,88))
feasible=[a for a in sets if qualified(a)]
assert len(feasible)==sel['counts']['all']
for name,rank,cases in [('U','train',sets),('J','exam',feasible)]:
    winner=max(cases,key=lambda a:round(float(a[rank]),10))
    assert int(winner['id'])==sel['selected'][name]['id']
flat=[]
for name in 'UJF':
    p=load(name)
    for i,x in enumerate(p['params']):flat.append(dict(net=name,index=i,value=x))
    with gzip.open(f'raw/exact_{name}.json.gz','rt') as f:obj=json.load(f)
    for t,prob in obj['purchases'].items():
        assert len(prob)==128 and all(0<=int(x)<=int(obj['unit']) for x in prob)
        q=sum(int(x)*(-1 if i<int(t) else 3) for i,x in enumerate(prob))
        if t in ('128','24','56','88'):
            r=obj['ratios']['gain'+t]
            assert q*int(r['denominator'])==int(r['numerator'])*10*int(obj['unit'])
store('weights',flat)
for day in z['dates']:
    k=np.where(np.arange(128)<day,z['noise'],z['restored']).astype(int)
    acts=load(f'actions{day}')
    gains[day]=load(f'gain{day}')
    for name,bits in acts.items():
        a=np.unpackbits(bits,axis=-1).astype(bool)
        money=np.where(a,k*5-22,0).sum(1)
        cond(money,gains[day][name])
        if name.startswith(('U_','J_','F_')):
            f,first,r,m,l,d,D=load(name[0])['spec']
            when=np.full(len(k),f)
            if name.endswith('_sealed'):when[:]=128
            last=np.full(len(k),-1)
            for t in range(128):
                ids=np.where(when==t)[0]
                cond(a[:,t],when==t)
                if name.endswith('_deprived'):
                    when[ids]+=f+1
                    continue
                new=k[ids,t];old=last[ids]
                sc=r*new+(4-r)*old
                dt=np.where(sc<l,D,np.where(sc<m,d,1))
                when[ids]+=np.where(old<0,first if first else np.where(new<4,16,1),dt)
                last[ids]=new
        elif name.startswith(('317','331','347')):
            assert not a.any()
        elif name in ['clock','always','stop','follow','likelihood']:
            e=np.zeros(len(k))
            for t in range(128):
                rule=np.full(len(k),t%8==7)
                if name=='stop':rule[:]=False
                if name=='always':rule[:]=True
                if name=='follow' and t>0:rule|=a[:,t-1]&(k[:,t-1]>=6)
                if name=='likelihood':rule|=e>0
                cond(a[:,t],rule)
                e=np.maximum(0,e+rule*(k[:,t]*np.log(1.4)+(8-k[:,t])*np.log(.6)))
        else:raise AssertionError(name)
        if day<128:
            rec=next(v for v in delays if v['policy']==name and int(v['tau'])==day)
            for typ,q in [('cycle',a),('noise_cycle',noise[name])]:
                good=(q[:,day-16:day].sum(1)<=4)&(q[:,day:day+16].sum(1)>0)&(q[:,104:].sum(1)>=12)
                near(rec[typ],good.mean())
            cond(a[:,:day],noise[name][:,:day])
            for t in [a,noise[name]]:
                first=np.where(t[:,day:],np.arange(day,128),128).min(1)
                if t is a:start=first
                else:cond(start,first)
    if day==128:noise={name:np.unpackbits(v,axis=-1).astype(bool) for name,v in acts.items()}
for rec in tallies:
    name=rec['policy']
    ts=[24,56,88] if rec['test']=='main' else [32,64,96]
    x=12*gains[128][name].astype('i8')+sum(gains[t][name] for t in ts)
    near(rec['weighted'],x.mean()/300)
print(len(sets),'grid rows checked for selection,',len(feasible),'matching full grid constraints')
print(len(gains)*len(acts)*8192*128,'test actions and paired outcomes verified')
print('Saved profiles and integer profit consistency OK')
