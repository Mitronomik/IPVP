"""Scalar float64 recursion over possible observations. No imports from training or vector evaluation."""
import csv,json,zipfile,io
import numpy as np
from pathlib import Path
from functools import lru_cache

def step(p,h,previous,signal,fee):
    u=np.array([[0,-1,1][previous],signal,(fee-.04)/.14-1 if fee is not None else 0])
    x=u@p['W'][:3]+h@p['W'][3:]+p['b']
    z,r=np.split(1/(1+np.exp(-x)),2)
    new=z*h+(1-z)*np.tanh(u@p['U'][:3]+(r*h)@p['U'][3:]+p['u'])
    scores=np.tanh(new@p['F']+p['f'])@p['V']+p['v']
    return new,int(np.argmax(scores[:3] if fee is not None else scores[3:]))

def measure(p,fee,free=False,limit=99,reset=False,reverse=False):
    # Probability of the two device states and the dead world is integrated separately.
    def go(t,h,prev,signal,n,has,device,truth):
        if reset:h=np.zeros(16)
        if t==len(fee):
            _,choice=step(p,h,prev,signal,None)
            return np.array([choice==truth,n,0.,0.,0.,0.,has],float)
        h,act=step(p,h,prev,signal,fee[t])
        if n>=limit:act=0
        if not act:return go(t+1,h,0,0,n,has,device,truth)
        miss=go(t+1,h,act,0,n+1,has,device,truth)
        if act==device:
            hit=go(t+1,h,act,(2*truth-1)*(-1 if reverse else 1),n+1,True,device,truth)
            result=.5*(miss+hit)
        else:result=miss
        result[2]+=fee[t]
        if n==2 and not has:result[3]+=.5 if act==device else 1.
        if n==3 and not has:result[4]+=1
        if has:result[5]+=1
        return result
    y=sum(w*.5*go(0,np.zeros(16),0,(2*truth-1)*int(free),0,free,device,truth)
          for device,w in [(0,.2),(1,.4),(2,.4)] for truth in (0,1))
    path=''
    h=np.zeros(16);a=0
    for v in fee:
        h,a=step(p,np.zeros(16) if reset else h,a,0,v)
        if len(path.replace('.',''))>=limit:a=0
        path+='.LR'[a]
    return dict(accuracy=y[0],mean_tests=y[1],mean_cost=y[2],p_reach3=y[3],p_fourth=y[4],redundant_tests=y[5],
                evidence=y[6],utility=y[0]-y[2],decoupled=.5-y[2]),path

def main():
    with open('results/scenarios.csv') as f:rows=list(csv.DictReader(f))
    low=[.04]*8
    args={'low':(low,),'cap3':(low,False,3),'one':(low,False,1),'free':(low,True),'high':([.32]*8,),
          'price_gap':([.04]*3+[.32]*2+[.04]*3,),'reverse':(low,False,99,False,True),
          'reset':(low,False,99,True),'cheap':([.02]*8,),'medium':([.1]*8,),'twelve':([.04]*12,)}
    errors=[];n=0
    for file in sorted(Path('artifacts').glob('*.zip')):
        with zipfile.ZipFile(file) as z:
            i=json.loads(z.read('metadata.json'))['index']
            for role in ['active','independent','observer']:
                p={k:np.load(io.BytesIO(z.read(f'{role}/1800/{k}.npy')),allow_pickle=False).astype(float) for k in ['W','b','U','u','F','f','V','v']}
                for case,inputs in args.items():
                    r,=[v for v in rows if int(v['index'])==i and v['case']==case and v['role']==role]
                    s,path=measure(p,*inputs)
                    if case!='free':assert path==r['path'],(i,role,case,path,r['path'])
                    errors.append(max(abs(value-float(r[k])) for k,value in s.items()))
                    n+=1
                print(file.stem,role,max(errors[-len(args):]),flush=True)
    print(n,'checked, max error',max(errors))
    assert n==396 and max(errors)<1e-5
if __name__=='__main__':main()
