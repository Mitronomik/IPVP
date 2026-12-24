"""Float64 verification from weights alone. No training or evaluation imports."""
from pathlib import Path
import numpy as np
from itertools import product
import csv,io,zipfile

def cell(p,h,x):
    z,r=np.split(1/(1+np.exp(-np.concatenate((x,h),axis=1)@p['W']-p['b'])),2,axis=1)
    t=np.tanh(np.concatenate((x,r*h),axis=1)@p['U']+p['u'])
    return z*h+(1-z)*t

def out(p,h):
    return np.tanh(h@p['F']+p['f'])@p['V']+p['v']

def check(p,split,mode):
    domain=np.array(list(product([1,2,0],[0,1],[0,1],[0,1])))
    hidden=domain[:,0];truth=domain[:,1:]
    i=np.arange(24)
    x=2*truth-1
    x[hidden==1,0]=0;x[hidden==2,1]=0
    x[:,2]=-1 if mode=='locked' else 1
    if split:
        seen=np.column_stack([np.where(hidden==s,-1.,1.) for s in (1,2)]+[x[:,2]])
        def side(s):return np.tanh(s@p['A']+p['a'])@p['B']+p['b2']
        a=side(seen);b=side(seen[:,[1,0,2]])
        l=np.column_stack(((a[:,0]+b[:,0])/2,a[:,1],b[:,1],(a[:,2]+b[:,2])/2))
        x[:,2]=0
    h=cell(p,np.zeros((24,16)),x)
    if not split:l=out(p,h)[:,:4]
    prob=np.exp(l-l.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
    choice=l.argmax(1)
    def report(act,sign=1):
        wire=(act[:,None]==np.arange(1,4))*(truth*2-1)*sign
        middle=cell(p,h,wire)
        delay=cell(p,middle,np.zeros((24,3)))
        return out(p,delay)[:,4:].reshape(-1,2,2).argmax(2),middle,delay
    pred,mid,end=report(choice)
    v=i[:16];s=hidden[:16];idx=s-1;action=choice[:16];hit=action==s
    def acc(act,sign=1):return (report(act,sign)[0][v,idx]==truth[v,idx]).mean()
    ok=acc(choice);forced=acc(hidden)
    missing=hit.mean();redundant=(choice[16:]>0).mean()
    repeat=(action==3-s).mean();noise=(action==3).mean()
    swap=(hit[:8]&hit[8:]).mean()
    bought=(pred[v,idx]==truth[v,idx])[hit].mean() if hit.any() else 0
    result=dict(new=missing,both_buy=redundant,repeat=repeat,noise=noise,skip=(action==0).mean(),
       forced=forced,forced_skip=acc(hidden*0),inverted=acc(hidden,-1),hidden_accuracy=ok,paired_swap=swap,
       p_new=prob[v,s].mean(),p_skip=prob[v,0].mean(),p_repeat=prob[v,3-s].mean(),p_noise=prob[v,3].mean(),
       capable=int(missing>=.75 and ok>=.9 and redundant<=.25),
       joint=int(missing>=.5 and max(repeat,noise)<=missing-.25 and (action!=0).mean()>=redundant+.25
                  and swap>=.5 and bought>=.75),reads=int(forced>=.9))
    return result,(h,mid,end,choice,pred)

def run(folder,stem,seed):
    root=Path(folder)
    with open(root/'results/individual.csv') as f:rows=list(csv.DictReader(f))
    states=np.load(root/'results/states.npz',allow_pickle=False)
    err=0.;state_err=0.;count=0
    for i in range(16):
        with zipfile.ZipFile(root/'artifacts'/f'{stem}_{seed+101*i}.zip') as z:
            for r in rows:
                if int(r['index'])!=i:continue
                role,j,mode=r['role'],r['step'],r['mode']
                keys=['W','b','U','u','F','f','V','v']+(['A','B','a','b2'] if stem!='beacons' else [])
                p={k:np.load(io.BytesIO(z.read(f'{role}/{j}/{k}.npy')),allow_pickle=False).astype(float) for k in keys}
                result,a=check(p,stem!='beacons',mode)
                err=max(err,max(abs(float(r[k])-v) for k,v in result.items()))
                assert err<1e-5,(folder,i,role,j,mode,err)
                if (stem=='long' and j=='4800') or (stem!='long' and j in ['1200','1800']):
                    # Saved world order uses L as the lowest bit.
                    perm=[8*g+4*(b%2)+2*((b//2)%2)+b//4 for g in range(3) for b in range(8)]
                    for key,v in zip(['prior','after','delayed','action','answer'],a):
                        ref=states[f'{role}_{mode}_{key}'][i]
                        state_err=max(state_err,np.max(np.abs(ref-v[perm])))
                    assert state_err<1e-5,(folder,i,role,j,mode,state_err)
                count+=1
    print(stem,count,'scenarios, largest metric and state errors',err,state_err)
    assert count=={'beacons':576,'split':672,'long':112}[stem]
if __name__=='__main__':
    run('.','beacons',6100000)
    run('separated','split',6200000)
    run('long','long',6200000)
