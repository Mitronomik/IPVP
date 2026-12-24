"""Enumerate the complete discrete test distribution. No training here."""
from model import *
from oracles import dist,checks
import csv, json,sys
from pathlib import Path
from math import comb

def load(task,seed,role,root='artifacts'):
    net=Net(seed+(100000 if task=='b5' else 0))
    if role!='init':
        with np.load(Path(root)/f'{task}_{seed}'/(role+'.npz')) as z:
            net.p={k:z[k] for k in z.files}
    return net

def choose(a,b):
    return (a>b).astype(float)+.5*(a==b)

def box(net,n):
    index=np.arange(4096)
    w,p=dist(12)
    c=np.maximum(p,1-p)
    x=np.zeros((n,len(w),2),'float32')
    x[:,:,0]=binary(bits(index,n).T)
    h,_=net.gru(x)
    logits,_=net.value(h)
    score=logits[:,0].astype(float)-logits[:,1].astype(float)
    def answer(show,y):
        z,_=net.gru(open_input(np.full(len(p),show),np.full(len(p),y)),h)
        return net.read(z).astype(float)
    ph=answer(False,0)
    oh=answer(True,1);ol=answer(True,0)
    hidden=p*choose(ph,.5)+(1-p)*choose(-ph,-.5)
    opened=p*choose(oh,.5)+(1-p)*choose(-ol,-.5)
    blind=np.dot(w,hidden)
    random=(blind+np.dot(w,opened))/2
    brier=np.dot(w,(ph-p)**2+p*(1-p))
    # For each possible first history integrate the second one in order of action merit.
    def mass_less(s,W):
        idx=np.argsort(s);z=s[idx];cum=np.r_[0,np.cumsum(W[idx])]
        return (cum[np.searchsorted(z,s,'left')]+cum[np.searchsorted(z,s,'right')])/2
    q=mass_less(score,w)
    acc=w@(opened*q+hidden*(1-q))
    prob=agree=s0=s1=s2=0.
    for j in range(0,len(w),128):
        sl=slice(j,j+128); m=w[sl,None]*w
        diff=c[sl,None]-c
        ok=np.abs(diff)>1.e-12
        r=choose(score[sl,None],score)
        hit=np.where(diff<0,r,1-r)
        prob+=m[ok].sum()
        agree+=(m*hit*ok).sum()
        suffix=ok&((index[sl,None]%256)==(index%256))
        s0+=m[suffix].sum()
        s1+=(m*hit*suffix).sum()
        s2+=(m*(2*r-1)*((opened-hidden)[sl,None]-(opened-hidden))/4*suffix).sum()
    assert abs(w@q-.5)<1e-10
    return dict(accuracy=acc,random=random,gain=acc-random,independent=random,
          choose_uncertain=agree/prob,non_tie_mass=prob,match8_mass=s0,match8_choice=s1/s0,match8_gain=s2/s0,
          open_read=w@opened,hidden_read=blind,hidden_brier=brier,oracle_gap=.8777973027570751-acc),dict(score=score,p=p,w=w,opened=opened,hidden=hidden,p_est=ph,read0=ol,read1=oh,h=h)

def control(net,blind=False,n=8):
    # one row per command, column per match mask
    cmd=np.arange(256)[:,None]
    mask=np.arange(256)[None,:]
    outcome=cmd^(255-mask)
    vals=[]
    for i in range(0,256,16):
        co=np.broadcast_to(cmd[i:i+16],(16,256)).ravel()
        obs=outcome[i:i+16].ravel()
        x=np.stack((binary(bits(co,n).T),binary(bits(obs,n).T)),axis=2)
        if blind:x[:,:,0]=0
        h,_=net.gru(x);v,_=net.value(h)
        vals.append(np.column_stack([v,h]))
    v=np.concatenate(vals).reshape(256,256,-1)
    take=choose(v[:,:,1],v[:,:,0])
    q=take.mean(0)
    b=bits(np.arange(256),8)
    k=b.sum(1)
    stats=np.array([q[k==j].mean() for j in range(9)])
    def prob(seq):
        return np.prod(np.where(b,seq,1.-np.array(seq)),1)
    def expected(seq,eff):
        weights=prob(seq)
        assert abs(weights.sum()-1)<1e-10
        return float(.65+(eff-.65)*(weights@q))
    reg=expected(.8,.8);null=expected(.5,.5)
    accuracy=(reg+null)/2
    # fair randomized commands + hidden commands => no signal
    if blind:assert abs(accuracy-.65)<1e-12
    a=prob(.8);z=prob(.5);weights=(a+z)*.5
    ok=weights@np.where(k>=6,q,1-q)
    flipped=weights@(take!=take[:,::-1]).mean(0)
    # cancellation, complete reversal, and a matched pair with opposite regime schedules
    loss=[expected([.8]*(8-j)+[.5]*j,.5) for j in range(9)]
    restore=[expected([.5]*(8-j)+[.8]*j,.8) for j in range(9)]
    # Optimal observer who knows that a change occurred j steps ago but not its direction.
    oracle=[]
    for j in range(9):
        aa=prob([.8]*(8-j)+[.5]*j);bb=prob([.5]*(8-j)+[.8]*j)
        oracle.append(float(.5*np.maximum(.65*(aa+bb),.5*aa+.8*bb).sum()))
    assert np.allclose(take.mean(axis=1).mean()*.15+.65,expected(.5,.8))
    # independent command shuffling keeps outcomes but destroys information.
    # Uniform commands ensure uniform marginal outcomes conditional on mode.
    new=.5*expected(.5,.8)+.5*expected(.5,.5)
    r=dict(accuracy=accuracy,gain=accuracy-.65,oracle_gap=.69892898825-accuracy,controlled=reg,
           independent=null,shuffled=new,match_rule=ok,flipped_decision=flipped,
           reverse=expected(.2,.2),immediate_reverse=expected(.8,.2),
           reversal_mix=.5*(expected(.2,.2)+null),**{f'k{i}':v for i,v in enumerate(stats)},
           **{f'loss{i}':v for i,v in enumerate(loss)},**{f'restore{i}':v for i,v in enumerate(restore)},
           **{f'change_oracle{i}':v for i,v in enumerate(oracle)})
    return r,dict(take=take,estimated=expit(v[:,:,1]),maskprob=weights,h=v[::16,:,2:],counts=k)

def write(fn,rows):
    with open(fn,'x',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)

def evaluate(seed,out,root='artifacts'):
    out=Path(out)
    for task in ('b0','b5'):
        rows=[]
        for role in (['active','replay','blind','init'] if task=='b5' else ['active','replay','init']):
            net=load(task,seed,role,root)
            for n in (([12,8,1] if role=='active' else [12]) if task=='b0' else ([8,1] if role=='active' else [8])):
                r,d=box(net,n) if task=='b0' else control(net,role=='blind',n)
                rows.append(dict(seed=seed,role=role,window=n,**r))
                if role=='active' and n in (12,8) and (n==12 or task=='b5'):
                    np.savez_compressed(out/f'{task}_{seed}.npz',**d)
        write(out/f'{task}_{seed}.csv',rows)
if __name__=='__main__':
    evaluate(SEEDS[int(sys.argv[1])],sys.argv[2] if len(sys.argv)>2 else 'results',sys.argv[3] if len(sys.argv)>3 else 'artifacts')
