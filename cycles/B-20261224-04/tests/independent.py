"""Recompute the primary and follow-up readouts from float64 scalar recurrences."""
from pathlib import Path
from itertools import product
import numpy as np
import csv,zipfile,io,json

def read_weights(z,role,component):
    p={}
    for k in 'W b U u F f R t V v'.split():
        name=f'final/{role}/{component}/{k}.npy'
        p[k]=np.load(io.BytesIO(z.read(name)),allow_pickle=False).astype(float)
    return p
def sigmoid(x):return 1/(1+np.exp(-x))
def cell(p,h,a,b):
    v=np.array([a,b])
    z,r=np.split(sigmoid(v@p['W'][:2]+h@p['W'][2:]+p['b']),2)
    return z*h+(1-z)*np.tanh(v@p['U'][:2]+(r*h)@p['U'][2:]+p['u'])
def value(p,h):return sigmoid(np.tanh(h@p['F']+p['f'])@p['V']+p['v'])
def pulse(p,c):
    last=0;h=np.zeros(16);a=[]
    for b in c:
        h=cell(p,h,2*b-1,2*last-1)
        last=int(np.argmax(value(p,h)));a.append(last)
    return tuple(a)
def solve(c,delay=2):
    # Closed form: cumulative parity along the arithmetic progression.
    return tuple(sum(c[j::-delay])%2 for j in range(len(c)))
def group(c):
    goal=solve(c)
    return solve(c,1)!=goal and not any(goal[i:]==goal[:-i] for i in [1,2,3])
def policy(p,hist):
    h=np.zeros(16)
    for symbol in hist:h=cell(p,h,2*int(symbol)-1,0)
    v=value(p,h)
    lamps=[int(np.argmax(cell(p,h,0,x)@p['R']+p['t'])) for x in [-1,1]]
    return v[0],int(np.argmax(v-[0,0,.04])),int(np.argmax(v[:2])),lamps
def estimates(p,g,stage):
    split=range(1,6) if 'longer' in stage else [3]
    rows=[c for c in product([0,1],repeat=6) if group(c)]
    assert len(rows)==53
    success=extra=0
    for c in rows:
        a=pulse(p,c);truth=solve(c)
        if a==truth:
            success+=1
            if all(a!=solve(c[:k])+solve(c[k:]) for k in split):extra+=1
    quality=success/53
    short=[]
    for l in [1,2,3]:
        delay=1 if stage in ['initial','stable'] else 2
        short.append(sum(pulse(p,c)==solve(c,delay) for c in product([0,1],repeat=l))/2**l)
    d={''.join(h):policy(g,h) for n in [2,4,6] for h in product('01',repeat=n)}
    conflict=['1100','0011']
    buy=lambda h:int(d[h][1]==2)
    select=(sum(map(buy,conflict))-buy('1111')-buy('0000'))/2
    drop=sum(abs(d[s[:2]][0]-.5)-abs(d[s][0]-.5) for s in conflict)/2
    def pay(s,m,fit,what):
        prob=.8 if m else .2
        _,choice,skip,lamps=d[s]
        decision={'gate':choice,'always':2,'never':skip}[what]
        if decision!=2:return .5 if decision else prob
        signal=.1+.8*fit*m
        return sum((.5 if channel else prob)*(signal if i else 1-signal) for i,channel in enumerate(lamps))-.04
    joint=lambda mode:sum(pay(s,m,quality,mode) for m in [0,1] for s in conflict)/4
    def avg(mode):
        return sum(.5*pay(s,m,sum(short)/3,mode)*(.8**s.count(str(m)))*(.2**s.count(str(1-m))) for s in d if len(s)==4 for m in [0,1])
    return dict(quality=quality,beyond_two=extra/53,gain=joint('gate')-joint('never'),
                selectivity=select,confidence_drop=drop,vs_fixed=avg('gate')-max(avg('always'),avg('never')))
def main():
    key=lambda row:(row['stage'],row['base'],row['role'])
    def dataset(name):
        with open('results/'+name+'.csv') as f:return {key(r):r for r in csv.DictReader(f) if r['final']=='1'}
    primary=dataset('models');extended=dataset('extra-models')
    results=[]
    for path in sorted([*Path('artifacts').glob('*.zip'),*Path('secondary/artifacts').glob('*.zip')]):
        with zipfile.ZipFile(path) as z:
            m=json.loads(z.read('metadata.json'))
            for role in ['agent','observer']:
                k=m['stage'],str(m['base']),role
                ref=estimates(read_weights(z,role,'p'),read_weights(z,role,'g'),m['stage'])
                errors=[abs(ref[field]-float(extended[k][field])) for field in ['quality','beyond_two','gain']]
                if k in primary:
                    errors+=[abs(ref[field]-float(primary[k][field])) for field in ['selectivity','confidence_drop','vs_fixed']]
                    errors.append(abs(ref['quality']-float(primary[k]['strict_agent'])))
                print(path.stem,role,max(errors))
                results.append(max(errors))
    print('final models',len(results),'largest absolute difference',max(results))
    assert len(results)==len(extended)==120 and len(primary)==60 and max(results)<1e-5
if __name__=='__main__':main()
