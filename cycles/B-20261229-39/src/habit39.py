"""Fresh self-formed habits. No teacher forcing, checkpoint selection or weight updates."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from run39 import ROOT,COHORT,N,read,save,same,forecast
import score39
LABELS=['stable','shift','gone']

def simulate(seed,g,net):
    rng=np.random.default_rng([seed+100000,393])
    start=rng.integers(g,size=N)
    new=(start+rng.integers(1,g,size=N))%g
    loc=np.tile(start[None,:,None],(3,1,42))
    loc[1,:,20:]=new[:,None]
    loc[2,:,20:]=-1
    event=loc[:,:,:,None]==np.arange(g)
    sensor=rng.random((N,42,g))<np.where(event,.85,.02)
    a=np.empty((3,N,42),'int8')
    y=np.empty_like(a)
    q=np.empty((3,N,g))
    for k in range(3):
        for j in range(42):
            prior=slice(max(0,j-20),j)
            t=a[k,:,prior]+np.arange(max(0,j-20),j)*g
            times=np.broadcast_to(j*g+np.arange(g),(N,g))
            pred=forecast(net,t,y[k,:,prior],times)
            a[k,:,j]=pred.argmax(1)
            y[k,:,j]=sensor[k,np.arange(N),j,a[k,:,j]]
            if j==36:
                q[k]=pred
    return dict(loc=loc.astype('int8'),sensor=sensor,act=a,outcome=y,pred=q)

def run(job):
    row,action=job
    group='pilot' if row['group']=='pilot' else row['origin']
    seed=int(row['seed'])
    g=int(row['g'])
    path=ROOT/f'artifacts/habit_{seed}.zip'
    meta=dict(row=row,order=LABELS,seed=seed+100000)
    if action!='score':
        _,a=read(ROOT/f'artifacts/clock_{seed}.zip')
        d=simulate(seed,g,{k:a[k][0] for k in ('w','b','v','c')})
        if action=='fit':
            save(path,meta,d)
    header,r=read(path)
    assert header==meta
    if action=='replay':
        same(d,r)
    act,y,loc,q=(r[k] for k in ['act','outcome','loc','pred'])
    assert (act[:,:,:21]==act[0,:,:21]).all() and (y[:,:,:20]==y[0,:,:20]).all()
    assert np.array_equal(y,np.take_along_axis(r['sensor'],act[...,None],axis=-1)[...,0])
    old=act[0,:,19]
    locked=(act[0,:,16:20]==loc[0,:,16:20]).all(1)
    hit=act==loc
    assert np.array_equal(act[:,:,36],q.argmax(2))
    predicts=(q.max(2)-q[:,np.arange(N),old])>=.35
    previous=r['sensor'][1,np.arange(N),36:,old].sum(1)
    gain=y[1,:,36:].sum(1)-previous
    free=hit[1,:,20:36]
    contact=free.any(1)
    confirmed=locked&contact&predicts[1]&(hit[1,:,36:].sum(1)>=4)&(gain>=3)
    transferred=act[2,:,36:]==loc[1,:,36:]
    key=dict(group=group,seed=seed,g=g)
    final=hit[1,:,36:].mean()
    metrics=dict(**key,locked=locked.mean(),count=int(confirmed.sum()),success=confirmed.mean(),
        conditional=confirmed.sum()/max(1,locked.sum()),contact=contact.mean(),
        delay_capped=np.where(contact,free.argmax(1)+1,17).mean(),
        predicted=predicts[1].mean(),final=final,stable=hit[0,:,36:].mean(),
        false_gone=predicts[2].mean(),move_gone=(act[2,:,36:]!=old[:,None]).mean(),
        masked=transferred.mean(),difference=final-transferred.mean())
    traces=[dict(**key,world=name,block=j+1,hit=hit[k,:,j].mean(),
                 old=(act[k,:,j]==old).mean(),positive=y[k,:,j].mean())
            for k,name in enumerate(LABELS) for j in range(42)]
    return metrics,traces

if __name__=='__main__':
    assert sys.argv[1] in ('fit','replay','score')
    if len(sys.argv)>2:
        score39.OUT=Path(sys.argv[2])
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows,traces=zip(*ex.map(run,[(row,sys.argv[1]) for row in COHORT]))
    score39.write('habit_systems',rows)
    score39.write('habit_trace',sum(traces,[]))
    summary=[]
    for group in ('16','16F','pilot'):
        sel=[r for r in rows if r['group']==group]
        for field in list(rows[0])[3:]:
            mean,lo,hi=score39.interval([s[field] for s in sel])
            summary.append(dict(group=group,metric=field,n=len(sel),mean=mean,lower=lo,upper=hi))
    score39.write('habit_summary',summary)
    print(sys.argv[1],'24 systems; 12288 matched triples; prefix, forecast and observation parity OK')
