"""Recompute the primary scores with a separate forward pass, no imports from src."""
import numpy as np
from pathlib import Path
import math,csv,sys
def read(p):
 with open(p) as fp:return list(csv.DictReader(fp))
def sig(z):return 1/(1+np.exp(-z))
def rec(p,x,h=None):
 d=len(p['u'])
 if h is None:h=np.zeros((len(x[0]),d))
 for i in x:
  z,r=np.split(sig(i@p['W'][:2]+h@p['W'][2:]+p['b']),2,axis=1)
  h=z*h+(1-z)*np.tanh(i@p['U'][:2]+(r*h)@p['U'][2:]+p['u'])
 return h
def get(p,h):
 return np.tanh(h@p['F']+p['f'])@p['V']+p['v']
def inputs(n):
 return np.array([[int(b) for b in format(i,'0'+str(n)+'b')] for i in range(2**n)])
def box(p,paid=False):
 y=inputs(12)
 a=b=np.ones(4096)/2
 for obs in y.T:
  a,b=((15*a+b)/16*np.where(obs,3/8,5/8),(a+15*b)/16*np.where(obs,5/8,3/8))
 w=a+b
 h=rec(p,np.stack([2*y.T-1,np.zeros_like(y.T)],2))
 logits=get(p,h)
 def pred(t):
  extra=np.zeros((2,len(w),2));extra[0,:,1]=t
  return ((rec(p,extra,h)@p['R']+p['t'])[:,0]>0).astype(float)
 h0=pred(0);stay=(a*(1-h0)+b*h0)/w;reveal=(a*(1-pred(-1))+b*pred(1))/w
 total=0.;unif=0.;never=0.;always=0.
 for j in range(0,len(w),128):
  sl=slice(j,j+128);m=w[sl,None]*w
  l=logits[sl,0,None]+logits[None,:,1];r=logits[sl,1,None]+logits[None,:,0]
  aa=.5*(reveal[sl,None]+stay)
  bb=.5*(stay[sl,None]+reveal)
  cc=.5*(stay[sl,None]+stay)
  first=l>=r
  act=np.where(first,aa,bb)
  if paid:
   buy=sig(np.maximum(l,r))-.17>=sig(logits[sl,2,None]+logits[None,:,2])
   total+=(m*np.where(buy,act-.17,cc)).sum()
   never+=(m*cc).sum();always+=(m*(act-.17)).sum()
  else:
   total+=(m*act).sum();unif+=(m*(aa+bb)/2).sum()
 if paid:return total,total-max(always,never)
 return total,total-unif
def b5(p,blind):
 y=inputs(8);total=0.
 for start in range(0,256,32):
  act=np.repeat(y[start:start+32],256,axis=0)
  obs=np.tile(y,(32,1))
  h=rec(p,np.stack([(2*act.T-1)*int(not blind),2*obs.T-1],axis=2))
  v=get(p,h);use=v[:,1]>v[:,0]
  prob=np.where(act==obs,.8,.2).prod(1)
  total+=np.sum(prob*np.where(use,.8,.65)+np.where(use,.5,.65)/256)/512
 return total,total-.65
def audit(root):
 vals=[]
 for d in sorted((root/'artifacts').iterdir()):
  task,seed=d.name.split('_')
  assert (d/'done').exists()
  x=np.load(d/'experience.npy',allow_pickle=False)
  assert x.shape==(2400,256) and x.dtype==np.uint32
  if task=='b0':
   active=(x>>24)&1;seen=(x>>25)&1;query=(x>>26)&1;answer=(x>>27)&1;reward=(x>>28)&1
   assert np.all((active!=query)|((answer==seen)==reward))
  if task=='paid': assert np.all(((x>>24)&3)<3)
  for f in sorted(d.glob('*.json')):
   with np.load(f.with_suffix('.npz')) as file:p={k:file[k].astype(float) for k in file.files}
   if task=='paid':
    s,g=box(p,True);row=read(d/'eval.csv')[0]; acc=float(row['utility']);gain=float(row['net_gain'])
   else:
    s,g=box(p) if task=='b0' else b5(p,f.stem=='blind')
    row=next(i for i in read(root/'results'/(d.name+'.csv')) if i['role']==f.stem)
    acc=float(row['accuracy']);gain=float(row['gain'])
   vals.append(max(abs(s-acc),abs(g-gain)))
   print(d.name,f.stem,'abs error in probability %.12g'%vals[-1])
 print('models',len(vals),'max discrepancy pp',max(vals)*100)
 assert len(vals)==30
 assert max(vals)<.00001
if __name__=='__main__':audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))
