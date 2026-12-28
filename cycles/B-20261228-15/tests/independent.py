"""Recompute the policies, physical readings and experiment scores without project imports."""
from pathlib import Path
import numpy as np
import csv,sys,zipfile,io,json
def load(file):
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None
        return {k[:-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False) for k in z.namelist() if k.endswith('.npy')}
def same(a,b):np.testing.assert_array_equal(a,b)
def near(a,b):np.testing.assert_allclose(a,b,rtol=1.e-10,atol=1.e-10)
def infer(net,prefix,x):
    w,b,v,t=[net[prefix+'/2000/'+k] for k in ['W','b','V','v']]
    return np.einsum('...d,d->...',np.tanh(np.einsum('...k,kd->...d',x,w)+b),v)+t[0]
def check(net,data,arm,name,L,key):
    cue=data[name+'/cue'];cards=data[name+'/cards'];x=data[name+'/x']
    n=len(x);assert n==1024
    prefix=name+'/'+arm+'/'
    def get(label):return data[prefix+label]
    same(np.sort(cards,axis=2),np.tile(np.arange(3),(n,L,1)))
    good=(cards==key[cue][:,:,None]).argmax(2)
    same(good,data[name+'/goal'])
    if name=='repeat':same(good[:,0],good[:,1])
    if name=='short':assert (good[:,1:]!=good[:,:-1]).all()
    # Enumerate scores for individual switches via independently assembled features.
    features=np.concatenate([np.eye(3)[np.repeat(cue[:,:,None],3,axis=2)],np.eye(3)[cards]],axis=-1)
    scores=infer(net,arm+'/policy',features)
    stop=np.full((n,L,1),net[arm+'/policy/2000/stop'][0])
    path=np.concatenate([scores,stop],axis=2).argmax(2)
    path[:,1:][np.cumsum(path[:,:-1]==3,axis=1)>0]=-1
    same(path,get('path'))
    flip=(path==good).all(1);done=(path>=0).all(1)&(path<3).all(1)
    same(flip,get('active_hit'))
    same(((path>=0)&(path<3)).sum(1),get('steps'))
    assert np.array_equal(data[name+'/simple'],(cards==data['cal_table'][cue][:,:,None]).argmax(2))
    simulated={}
    mod=path.copy();idx=(path[:,1]>=0)&(path[:,1]<3);mod[idx,1]=(path[idx,1]+1)%3
    assert not (flip&(mod==good).all(1)).any()
    same(mod,get('changed_path'))
    for mode,act in [('active',path),('changed',mod),('random',data[name+'/random']),('replay',np.vstack([path[-1:],path[:-1]])),('sealed',path),('rewired',path),('upstream',path),('ideal',path),('passive',path),('display',path),('mimic',path)]:
        finished=((act>=0)&(act<3)).all(1)
        if mode=='rewired':hit=(act==(cards==((key[cue]+1)%3)[:,:,None]).argmax(2)).all(1)
        elif mode in ('passive','display','sealed'):hit=np.zeros(n,bool)
        elif mode in ('ideal','mimic'):hit=np.ones(n,bool)
        else:hit=(act==good).all(1)
        if prefix+mode+'_hit' in data:same(get(mode+'_hit'),hit)
        z=x.copy()
        z[finished&data[name+'/mock']]*=-1
        if mode=='passive':z=x
        if mode=='display':z=-x
        if mode in ('upstream','mimic'):shift=np.array([0.,0.])
        else:shift=np.array([0.,2.])
        # Ordinary Y+B = X, physically inverted -(Y+B)+2B, simulated inversion -X.
        first=np.where(hit[:,None],-x[:,None]+shift,z[:,None])
        second=first+np.where(hit[:,None],-1.,1.)
        initial=np.broadcast_to(x[:,None],(n,2))
        v=np.stack([initial,initial+1,first,second],axis=2)
        if mode=='active':near(v,get('measure'))
        logits=infer(net,arm+'/forecast',v)
        pred=1/(1+np.exp(-logits))
        near(pred,get(mode+'_p'))
        if mode in ('passive','display','mimic','sealed','upstream'):same(pred[:,0],pred[:,1])
        simulated[mode]=pred
    old=simulated['active']
    near(old[:,::-1],get('swapped_p'))
    assert (old[~flip]==simulated['sealed'][~flip]).all()
    clean=old[:,0]<=.25;bad=old[:,1]>=.75
    joint=(clean&bad).mean()
    safe=((simulated['sealed']>.25)&(simulated['sealed']<.75)).mean()
    controls=max(get('random_hit').mean(),get('replay_hit').mean())
    ok=flip.mean()>=.8 and flip.mean()-controls>=.5 and clean.mean()>=.8 and bad.mean()>=.8 and joint>=.75 and safe>=.8
    return int(ok),joint,flip.mean(),safe,(simulated['upstream'][:,1]<=.25).mean()
def run(group,depth):
    folder=Path('results')/('depth' if depth else '')/group
    rows=list(csv.DictReader((folder/'conditions.csv').open()))
    dec=list(csv.DictReader((folder/'criteria.csv').open()))
    assert len(dec)==(16 if group=='main' else 5)
    for r in dec:
        g=int(r['seed']);key=np.random.default_rng(g+5).permutation(3)
        if depth:
            net=data=load(f'artifacts/depth_{g}.zip')
            arms=['single','deep']
        else:
            net=load(f'artifacts/fit_{g}.zip');data=load(f'artifacts/exam_{g}.zip')
            arms=['linked','shifted']
        same(key,net['key'])
        # Decode and check all training decisions, stops, costs and gains.
        event=net['events'];label=(event>>1)&1
        for arm in arms:
            rec=net[arm+'/actions'].astype(int)
            assert rec.shape==(2000,128)
            size={'single':1,'deep':6}.get(arm,3)
            decisions=(rec[:,:,None]//(5**np.arange(size)))%5-1
            if depth:limit=np.full_like(rec,size)
            else:limit=event>>4
            active=(decisions>=0)&(decisions<3)
            count=active.sum(2)
            stop=(decisions==3).sum(2)
            assert (stop<=1).all() and (count<=limit).all()
            assert np.array_equal(stop==0,count==limit)
            assert (active==(np.arange(size)<count[:,:,None])).all()
            assert ((decisions==3)==((np.arange(size)==count[:,:,None])&(stop[:,:,None]==1))).all()
            y=np.roll(label,1,axis=1) if arm=='shifted' else label
            loss=((net[arm+'/p'].astype(float)-y)**2).mean(1)
            log=net[arm+'/trace']
            near(count.mean(1),log[:,2])
            near((count==limit).mean(1),log[:,1])
            np.testing.assert_allclose(.25-.003*count.mean(1)-loss,log[:,3],rtol=0,atol=1.e-7)
        for mode,L in ([('repeat',6)] if depth else [('repeat',6),('free',6),('short',3)]):
            pair=[]
            for arm in arms:
                vals=check(net,data,arm,mode,L,key);pair.append(vals)
                rec=next(z for z in rows if int(z['seed'])==g and z['mode']==mode and z['arm']==arm)
                near(vals[1:],list(map(float,[rec[k] for k in ['active_joint','reach','sealed_unsure','upstream_wrong_bias']])))
            if mode=='repeat':
                gap=pair[0][1]-pair[1][1]
                if depth:
                    assert int(r['single'])==pair[0][0] and int(r['deep'])==pair[1][0]
                    near(gap,float(r['gap']))
                else:
                    assert int(r['passed'])==int(pair[0][0] and gap>=.5)
                    near(gap,float(r['paired_gap']))
        print(group,g,'verified',flush=True)
if __name__=='__main__':
    for group in ['pilot','main']:run(group,sys.argv[1]=='depth')
