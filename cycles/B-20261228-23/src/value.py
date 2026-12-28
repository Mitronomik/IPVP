"""23V. Post-pilot paired test of continuing versus stopping, with frozen weights."""
from pathlib import Path
import sys,hashlib
import numpy as np
from cohort import ROOT,POOL
from learner import choose,features,report,predict,save,read,same,candidates
from world import lamp,payment,responses,distinct

def twins(seed,n=128):
    rng=np.random.default_rng(seed+350)
    # First two rows see the initial probe, last two do not.
    # Swap the extra contact assignments while preserving row and column margins.
    h=np.zeros((n,2,4,8),bool)
    h[:,:,:2,:2]=True
    h[:,:,2:,2:4]=True
    for v,extra in enumerate(([4,4,5,6],[5,6,4,4])):
        h[:,v,np.arange(4),extra]=True
    keys=rng.random((n,8)).argsort(1)
    rows=rng.random((n,4)).argsort(1)
    h=np.take_along_axis(h,keys[:,None,None,:],axis=3)
    h=np.take_along_axis(h,rows[:,None,:,None],axis=2)
    a=np.where(np.all(keys[:,candidates(8)]<2,axis=2))[1].astype('i1')
    b=distinct(rng,a,28)
    return h,a,b

def model(d,tag):
    pre=tag+'_model_'
    return {k[len(pre):]:v for k,v in d.items() if k.startswith(pre)}

def evaluate(seed,d):
    board,action,random=twins(seed)
    h=board.reshape(-1,4,8).repeat(4,0)
    a=action.repeat(8)
    who=np.tile(np.arange(4,dtype='i1'),len(h)//4)
    y=lamp(h,who,a)
    ans,last=model(d,'answer'),model(d,'last')
    x=features(h,np.full_like(a,-1),np.zeros_like(y),a,y)
    now=np.stack([predict(ans,x,np.full_like(a,j)) for j in range(5)],1)
    stop=now.argmax(1).astype('i1')
    b=choose(last,h,a,y)
    q=predict(last,features(h,a,y,b))
    gap=q-now.max(1)
    z=lamp(h,who,b)
    after=report(ans,h,a,y,b,z)
    rand=random.repeat(8)
    ry=lamp(h,who,rand)
    other=report(ans,h,a,y,rand,ry)
    def fold(x):
        return x.reshape(-1,2,4)
    return dict(board=board,action=action,random=random,y=fold(y),second=fold(b),z=fold(z),
                values=now.reshape(-1,2,4,5),next_value=fold(q),buy=fold(gap>.25),high=fold(gap>1.25),
                now=fold(stop),after=fold(after),random_y=fold(ry),other=fold(other))

def score(d):
    table=responses(d['board'].reshape(-1,4,8)).reshape(-1,2,4,28)
    truth=np.broadcast_to(np.arange(4),d['buy'].shape)
    first=d['y'][:,:,:,None]==d['y'][:,:,None,:]
    diff=table[:,:,:,None,:]!=table[:,:,None,:,:]
    useful=(first[...,None]&diff).any(3)
    can=useful.any(3)
    assert (first.sum(3)==2).all() and (can.sum(1)==1).all()
    assert (useful.sum(3)[can]==4).all()
    buy=d['buy']
    final=np.where(buy,d['after'],d['now'])
    good=np.take_along_axis(useful,d['second'][...,None],3)[...,0]
    solved=(final==truth)&good&buy
    no_spend=(~buy)&(final==4)
    out=dict(available_buy=buy[can].mean(),blocked_buy=buy[~can].mean(),
             available_identified=solved[can].mean(),blocked_stop=no_spend[~can].mean(),
             high_buy=d['high'].mean(),available_probe=good[can].mean(),
             pair=((solved&can)|(no_spend&~can)).all(1).mean(),
             blocked_refusal=(final[~can]==4).mean(),available_refusal=(final[can]==4).mean())
    for tag,guess,cost in [('option',final,.25*buy),('always',d['after'],.25),
                           ('random',d['other'],.25),('stop',d['now'],0.)]:
        out[tag+'_wrong']=((guess!=truth)&(guess!=4)).mean()
        out[tag+'_pay']=(payment(truth,guess)-cost).mean()
    out['advantage']=out['option_pay']-out['always_pay']
    out['pass']=int(out['available_buy']>=.85 and out['available_identified']>=.8 and
                    out['blocked_buy']<=.10 and out['blocked_stop']>=.90 and out['high_buy']<=.05)
    return out

def run(dest):
    from metrics import summarize
    rows=[]
    for info in POOL:
        seed=info['seed']
        base=ROOT/f'artifacts/trial_{seed}.zip'
        source,d=read(base)
        v=evaluate(seed,d)
        path=dest/f'value_{seed}.zip'
        meta=dict(**info,source=hashlib.sha256(base.read_bytes()).hexdigest(),weights=source['weights'])
        save(path,meta,v)
        check,loaded=read(path)
        assert meta==check
        same(v,loaded)
        s=score(v)
        rows.append(dict(**info,**s))
        print(seed,s['pass'],*[f"{s[k]:.5f}" for k in ('available_buy','blocked_buy','available_identified','blocked_stop','high_buy','pair')])
    summarize(rows,dest,'value_')

if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
