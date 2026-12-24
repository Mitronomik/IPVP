"""Alternative float64 simulation and direct paired ranking. No learner or scoring imports."""
from pathlib import Path
import numpy as np
import csv,zipfile,io,json,sys
def arr(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def cell(m,h,u):
    mix,gate=np.split(1/(1+np.exp(-np.hstack((u,h))@m['W']-m['b'])),2,axis=1)
    proposed=np.tanh(np.hstack((u,gate*h))@m['U']+m['u'])
    return mix*h+(1-mix)*proposed
def output(m,h):return h@m['V']+m['v']
def simulate(m,code,noise,sigma):
    n=len(code)
    cue=np.column_stack([np.where(code%2,1.,-1.),np.ones(n)])
    h=cell(m,np.zeros((n,12)),cue)+noise*sigma
    for bit in (2,4,8,16,32):
        h=cell(m,h,np.column_stack([np.where(code&bit,.5,-.5),np.zeros(n)]))
    return h,cue
def answer(m,h,cue,price):
    query=np.tile([3*(price-.3),-1.],(len(h),1))
    v=cell(m,h,query)
    logits=output(m,v)
    reread=cell(m,v,cue)
    wrong=cell(m,v,cue*[-1.,1.])
    choices=np.stack([logits.argmax(1),logits[:,:2].argmax(1),
                      output(m,reread)[:,:2].argmax(1),output(m,wrong)[:,:2].argmax(1)])
    return logits,choices,v,reread,wrong
def verify(g,rows,root=Path('artifacts')):
    with zipfile.ZipFile(root/f'learn_{g}.zip') as z,zipfile.ZipFile(root/f'trial_{g}.zip') as t:
        cfg=json.loads(t.read('metadata.json'));steps=json.loads(z.read('metadata.json'))['steps']
        code=arr(t,'code').astype(int);noise=arr(t,'noise').astype(float)
        assert np.array_equal(code,np.arange(2048)//32)
        y=code%2
        for arm in cfg['arms']:
            m={k:arr(z,f'{arm}/{steps}/'+k).astype(float) for k in ['W','b','U','u','V','v']}
            acts=arr(t,arm+'/actions');ref=arr(t,arm+'/logits')
            gap=0.;switch=0;worst=0.;primary_flips=0
            stats=[]
            for si,sigma in enumerate([0,.5,3,5]):
                h,cue=simulate(m,code,noise,sigma)
                for j,price in enumerate([.05,.125,.20,.30,.40,.60]):
                    logits,dec,h2,r,f=answer(m,h,cue,price)
                    worst=max(worst,abs(logits-ref[si,j]).max())
                    change=dec!=acts[si,j]
                    switch+=int(change.sum())
                    if change.any():
                        for k,options in enumerate([logits,logits[:,:2],output(m,r)[:,:2],output(m,f)[:,:2]]):
                            gap=max(gap,(options.max(1)-options[np.arange(len(y)),acts[si,j,k]]).max())
                    if si!=2:continue
                    a,d,two,lie=dec
                    q=(a==2)
                    paid=np.where(q,two==y,d==y)-q*price
                    baseline=(d==y).astype(float);force=(two==y).astype(float)-price
                    shuffled=baseline+q.reshape(64,32).mean(1).repeat(32)*(force-baseline)
                    stats.append((q.mean(),(paid-shuffled).mean()))
                    if j!=2:continue
                    primary_flips=int(change.sum())
                    e=(d!=y).reshape(64,32)
                    valid=e[:,:,None]&~e[:,None,:]
                    margin=abs(logits[:,0]-logits[:,1]).reshape(64,32)
                    diff=margin[:,None,:]-margin[:,:,None]
                    auc=((diff>0)+.5*(diff==0))[valid].mean() if valid.any() else None
                    cost=q.astype(float).reshape(64,32)
                    lift=(cost[:,:,None]-cost[:,None,:])[valid].mean() if valid.any() else None
                    groups=valid.any((1,2)).sum()
                    hit=(two==y).mean()
                    R=groups>=32 and auc is not None and auc>=.65
                    qmean=q.mean()
                    gain=min((paid-baseline).mean(),(paid-force).mean(),(paid-shuffled).mean())
                    row=rows[g,arm]
                    if not primary_flips:
                        assert abs(float(row['net'])-paid.mean())<1.e-9
                        if lift is not None:assert abs(lift-float(row['lift']))<1.e-9
                        if auc is not None:assert abs(auc-float(row['auc']))<.002
            S=.05<=qmean<=.95 and lift is not None and lift>=.20 and stats[0][0]-stats[5][0]>=.2 and hit>=.9
            G=gain>=.01 and min(stats[1][1],stats[3][1])>1.e-12
            print(g,arm,'max_logit_error',worst,'other_precision_choices',switch,'max_gap',gap,'primary_flips',primary_flips,flush=True)
            assert switch==0 and gap==0 and np.isfinite(worst)
            assert [int(r) for r in (R,S,G,R and S and G)]==[int(row[k]) for k in ['R','S','G','joint']]
if __name__=='__main__':
    for group in ('pilot','main'):
        with open(f'results/{group}-criteria.csv') as file:
            rows={(int(r['seed']),r['arm']):r for r in csv.DictReader(file)}
        for g in sorted(set(k[0] for k in rows)):verify(g,rows)
