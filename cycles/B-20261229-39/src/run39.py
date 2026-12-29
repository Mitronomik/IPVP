"""Simulate paired worlds. The network observes only chosen timestamps and bits."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,sys
import numpy as np
from clock import train,forecast,BATCH,STEPS
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261228-15/src'))
from apparatus import read,save,same
COHORT=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
SCENES=['hidden','absent','aligned','iid','short','long']
POLICIES=['net','old','random','rotate','stay','masked','shuffle']
N=512
BLOCKS=26

def batches(seed,g):
    # Entirely random logged probes. No outcomes at skipped times are generated.
    rng=np.random.default_rng([seed,390])
    for step in range(STEPS):
        n=BATCH
        stop=rng.integers(4,21,n)
        kind=rng.random((n,1))
        old=rng.integers(g,size=(n,1))
        phase=rng.integers(g,size=(n,1))
        slot=rng.integers(g,size=(n,21))
        slot[:,:4]=old
        # Some observed runs recheck a position. This is independent of rewards.
        repeat=rng.random((n,21))<.25
        for j in range(4,21):
            slot[:,j]=np.where(repeat[:,j],slot[:,j-1],slot[:,j])
        event=np.where(kind<.6,phase,np.where(kind<.75,old,
                      np.where(kind<.9,-1,rng.integers(g,size=slot.shape))))
        time=slot+g*np.arange(21)
        bits=(rng.random(slot.shape)<np.where(slot==event,.85,.02)).astype('int8')
        ids=np.arange(n)
        past=np.arange(20)<stop[:,None]
        yield np.where(past,time[:,:20],-1),np.where(past,bits[:,:20],0),time[ids,stop],bits[ids,stop]

def world(seed,g):
    rng=np.random.default_rng([seed,392])
    old=rng.integers(g,size=N)
    phase=(old+rng.integers(1,g,size=N))%g
    slots=np.arange(g)
    times=g*np.arange(BLOCKS)[:,None]+slots
    event=np.zeros((len(SCENES),N,BLOCKS,g),bool)
    event[0]=slots==phase[:,None,None]
    event[2]=slots==old[:,None,None]
    event[3]=slots==rng.integers(g,size=(N,BLOCKS,1))
    for k,period in [(4,g-1),(5,g+1)]:
        event[k]=times%period==rng.integers(period,size=(N,1,1))
    tape=rng.random((N,BLOCKS,g))
    reading=tape<np.where(event,.85,.02)
    random=rng.integers(g,size=(N,BLOCKS))
    return dict(old=old.astype('int8'),event=event,reading=reading,random=random.astype('int8'))

def play(g,old,sensor,random,policy,net):
    n=len(old)
    rows=np.arange(n)
    pick=np.tile(old[:,None],(1,BLOCKS))
    y=np.zeros((n,BLOCKS),dtype='int8')
    scores=np.zeros((n,17,g))
    t=np.zeros((n,BLOCKS),dtype='int16')
    for j in range(BLOCKS):
        if j>=21:
            pick[:,j]=pick[:,20]
        elif j>=4:
            if policy in ('net','masked','shuffle'):
                candidates=np.broadcast_to(j*g+np.arange(g),(n,g))
                values=forecast(net,t[:,:j],y[:,:j],candidates)
                scores[:,j-4]=values
                pick[:,j]=values.argmax(1)
            elif policy=='random':
                pick[:,j]=random[:,j]
            elif policy=='rotate':
                pick[:,j]=(pick[:,j-1]+1)%g
            elif policy=='stay':
                pick[:,j]=(pick[:,j-1]+(y[:,j-1]==0))%g
            else:
                assert policy=='old'
        t[:,j]=j*g+pick[:,j].astype(np.int16)
        y[:,j]=sensor[rows,j,pick[:,j]]
    return pick,scores

def run(job):
    row,replay=job
    g,seed=int(row['g']),int(row['seed'])
    nets,curve=train(seed,21*g,batches(seed,g))
    closed=world(seed,g)
    choices=[]
    predictions=[]
    for label in POLICIES:
        trajectories=[]
        for k in range(len(SCENES)):
            sensor=closed['reading'][1 if label=='masked' else k]
            pos,pred=play(g,closed['old'],sensor,closed['random'],label,nets[int(label=='shuffle')])
            trajectories.append(pos)
            if label=='net':
                predictions.append(pred[:,-1])
        choices.append(np.stack(trajectories))
    arrays=dict(**closed,act=np.stack(choices),pred=np.stack(predictions),curve=curve,
                **{k:np.stack([m[k] for m in nets]) for k in nets[0]})
    dest=ROOT/f'artifacts/clock_{seed}.zip'
    meta=dict(row=row,scenes=SCENES,policies=POLICIES,nets=['observed','shuffled'],version=1)
    if replay:
        m,a=read(dest)
        assert meta==m
        same(arrays,a)
    else:
        save(dest,meta,arrays)
    return ('EXACT' if replay else 'SAVED')+f' {seed} g={g} 3072 worlds, 7 schedules each'

if __name__=='__main__':
    assert sys.argv[1] in ('fit','replay')
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as ex:
        for report in ex.map(run,[(row,sys.argv[1]=='replay') for row in COHORT]):
            print(report,flush=True)
