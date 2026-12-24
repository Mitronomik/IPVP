"""Finite witness test. No intervention response is queried without exact support."""
from itertools import product
from pathlib import Path
import csv
BITS=(0,1)
TOL=1e-10
NO='INSUFFICIENT_COVERAGE'
def state(history):
    z=0
    for bit in history[5:]:z^=bit
    return (*history[:5],z)
def flip(bits,*which):
    return tuple(int(i in which)^v for i,v in enumerate(bits))
def support(family):
    sets=[set(),set()]
    for h in product(BITS,repeat=8):
        if family=='locked' and h[:2]!=h[2:4]:continue
        sets[h[5]].add(state(h))
    return sets
def read(s,model):
    a,b,c,d,_,_=s
    w={'shared':1.,'split':0.,'weak':.1}[model]
    return a,b,w*(a==b)+(1-w)*(c==d)
def interventions(h):
    s=state(h)
    yield 'empty',s
    yield 'same',state(flip(h,6,7))
    for k in range(6):yield 'bit'+str(k),flip(s,k)
    for k in (0,1):
        donor=flip(h,k,k+2)
        yield 'history'+str(k),state(donor)
        memory=state(donor)
        yield 'whole'+str(k),tuple(memory)
        yield 'both'+str(k),tuple(memory[i] if i in (k,k+2) else v for i,v in enumerate(s))

def classify(rows):
    # Input is only six anonymous rows. Each row is a triple of absolute changes.
    if any(v is None for v in rows):return NO
    first=[r[2] for r in rows if r[0]>=.95 and r[1]<=TOL]
    second=[r[2] for r in rows if r[1]>=.95 and r[0]<=TOL]
    other=[r[2] for r in rows if max(r[:2])<=TOL]
    if len(first)!=1 or len(second)!=1:return 'FAIL'
    pair=first+second
    if min(pair)>=.95:return 'shared'
    if max(pair)<=TOL and sum(d>=.95 for d in other)==2:return 'split'
    if min(pair)>=.05 and max(pair)<=.20 and sum(.8<=d<=.95 for d in other)==2:return 'weak'
    return 'FAIL'
def write(file,data):
    with open(file,'w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerows(data)
def run():
    raw=[['family','half','model','history','source','test','candidate','accepted','dx','dy','de']]
    groups=[['family','half','model','reachable','state_space','test','total','accepted','excluded','coverage','dx','dy','de']]
    labels=[['family','half','model','ordinary_accuracy','identified']]
    def bits(seq):return ''.join(map(str,seq))
    for family in ['free','locked']:
        sets=support(family)
        for half in BITS:
            trials={}
            for x,y,h,t,u in product(BITS,repeat=5):
                hist=(x,y,x,y,h,half,t,u)
                s=state(hist)
                assert s in sets[half]
                for name,target in interventions(hist):
                    trials.setdefault(name,[]).append((hist,s,target,target in sets[1-half]))
            for model in ['shared','split','weak']:
                effects={}
                correct=[]
                for name,rows in trials.items():
                    values=[]
                    for hist,s,target,ok in rows:
                        base=read(s,model)
                        correct.append(base==(hist[0],hist[1],int(hist[0]==hist[1])))
                        delta=['']*3
                        if ok:
                            delta=[abs(a-b) for a,b in zip(base,read(target,model))]
                            values.append(delta)
                        raw.append([family,half,model,bits(hist),bits(s),name,bits(target),int(ok),*delta])
                    n=len(values);cov=n/len(rows)
                    effect=tuple(sum(v)/n for v in zip(*values)) if n>=28 and cov>=.90 else None
                    effects[name]=effect
                    groups.append([family,half,model,len(sets[1-half]),64,name,len(rows),n,len(rows)-n,cov,*(effect or ['']*3)])
                random_control=tuple((a+b)/2 for a,b in zip(effects['bit4'],effects['bit5']))
                groups.append([family,half,model,len(sets[1-half]),64,'random_inert',64,64,0,1.,*random_control])
                pred=classify([effects['bit'+str(j)] for j in (5,2,4,0,3,1)])
                labels.append([family,half,model,sum(correct)/len(correct),pred])
    write('pairs.csv',raw);write('coverage.csv',groups);write('labels.csv',labels)
if __name__=='__main__':run()
