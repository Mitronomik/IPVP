"""Recompute the main experiment directly from matrices and binary observations."""
import csv, io, json, zipfile, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def unpack(p):
    with zipfile.ZipFile(p) as z:
        assert not z.testzip()
        return json.loads(z.read('metadata.json')), {s[:-4]:np.load(io.BytesIO(z.read(s)),allow_pickle=False)
            for s in z.namelist() if s.endswith('.npy')}

def net(d,name,x):
    def w(k):
        return d[name+'_'+k]
    return np.tanh(x@w('w')+w('b'))@w('v')+w('a')[0]

def close(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-10,rtol=0)

def same(x,y):
    assert np.array_equal(x,y)

def verify(row):
    seed=int(row['seed'])
    info,d=unpack(ROOT/f'artifacts/probe_{seed}.zip')
    path=ROOT.parent/'B-20261228-26/artifacts'/f"single_{row['parent']}.zip"
    assert info['parent_sha']==hashlib.sha256(path.read_bytes()).hexdigest()
    _,old=unpack(path)
    a,b=old['code'],old['decoder']
    same(a,d['code'])
    same(b,d['decoder'])
    n=256
    k=np.arange(n*5)
    ix,m=k//5,k%5
    i=k[::5]
    f=d['fault'][ix]
    mat=np.tile(b,(5*n,1,1))
    internal=(m==0)|(m==2)
    external=(m==1)|(m==3)
    mat[k[internal],:,f[internal]]*=-1
    same(mat,d['pre'])
    amp=d['amp'][ix].astype(float)
    obs=(amp[...,None]*a.T[None,:,None,:]+d['noise'][ix])/100
    def execute(x,w):
        signal=np.einsum('nkta,nab->nktb',x,w)
        assert np.all(abs(signal).argmax(-1)==np.arange(5)[None,:,None])
        return (np.rint(np.einsum('nktk->nkt',signal)*25)*4).astype(int)
    step=execute(obs,mat)
    same(step[:,:,9:],d['pre_future'])
    reverse=(f[:,None]==np.arange(5))&external[:,None]
    actual=step[:,:,:9]*np.where(reverse,-1,1)[...,None]
    fail=((amp[:,:,:9]+actual)**2>.2*amp[:,:,:9]**2)^(d['draw'][ix]==0)
    same(fail[:,:,:4],d['history'])
    same(fail[:,:,4:],d['offers'][:,:,0])
    same(fail[:,:,4:],d['offers'][:,:,1])
    # Reconstruct the frozen 26R proposal, including its decision to abstain.
    h=2*fail[:,:,:4].mean(2)-1
    def evaluate(tag,h,r,t=None,w=None):
        cols=[h,1.*(r==0),1.*(r==1)]
        if t is not None:
            cols.extend([t,w])
        return net(old,tag,np.stack(np.broadcast_arrays(*cols),-1))
    def edit(x,r,t):
        return evaluate('editor',x,r,t,1.)-evaluate('editor',x,r,t,0.)-.04
    q=np.stack([evaluate('selector',h,r)-evaluate('selector',h,2)-.075 for r in (0,1)],-1)
    vals=np.c_[q.reshape(len(k),10),edit(h,2,0.),np.zeros(len(k))]
    p=d['legacy_plan']
    assert np.all((0<=p)&(p<16))
    close(vals[k,p],vals.max(1))
    direction=np.minimum(np.where(p<10,p//2,p-10),4)
    t=np.where(p<10,2*fail[k,direction,4:].mean(1)-1,0.)
    utility=edit(h[k,direction],np.where(p<10,p%2,2),t)
    loc=np.where((p!=15)&(utility>0),direction,5)
    same(loc,d['candidate'])
    alert=loc<5
    # Reconstruct the two-bank circuit and every selectable probe score.
    keys=d['key'][ix].copy()
    blocked=(m==2)|(m==3)
    keys[k[blocked],d['missing'][ix[blocked]]]=-1
    trace=(keys[:,:,None,None]!=np.arange(5)[None,None,:,None])^(d['pulse_noise'][ix]<1)
    same(trace,d['trace'])
    inputs=np.stack([2*trace[:,0,np.arange(25)//5].mean(-1)-1,
                     2*trace[:,1,np.arange(25)%5].mean(-1)-1],-1)
    score=net(d,'selector',inputs)-.05
    close(score,d['values'])
    bits=np.unpackbits(d['e_tape'],axis=1)
    direct=bits[d['e_act']==2,19:23].mean()
    close(direct,d['prior'][0])
    assert direct<.62
    query=alert&(score.max(1)>.62)
    plan=d['active_plan'].astype(int)
    same(query,plan>=0)
    close(score[k[query],plan[query]],score[query].max(1))
    free=query&(plan//5==keys[:,0])&(plan%5==keys[:,1])
    same(free,d['active_free'])
    # Actually run the selected operations using the damaged matrix.
    ta=d['probe_amp'][ix].astype(float)
    tobs=(ta[...,None]*a.T[None,:,None,:]+d['probe_noise'][ix])/100
    qstep=execute(tobs,mat)
    c=np.minimum(loc,4)
    cmd=qstep[k,c]*np.where((f==c)&external&~free,-1,1)[:,None]
    failures=((ta[k,c]+cmd)**2>.2*ta[k,c]**2)^(d['probe_draw'][ix,c]==0)
    same(np.where(query,np.packbits(failures,axis=1)[:,0],0),d['active_answer'])
    xin=np.column_stack([inputs[k[query],plan[query]],2*failures[query].mean(1)-1])
    r=len(xin)
    pred=np.column_stack([np.full(r,.62)]+[net(d,'actor',np.c_[xin,np.full(r,v)]) for v in [-1.,1.]])
    close(pred,d['decision_values'][query])
    action=alert.astype(int)
    action[query]=1+pred.argmax(1)
    same(action,d['active_action'])
    for tag in ['candidate','history','offers','trace','active_plan','active_answer','active_action']:
        same(d[tag][i+2],d[tag][i+3])
    for tag in ['candidate','history','offers','trace','active_plan','hidden_answer','hidden_action']:
        same(d[tag][i],d[tag][i+1])
    # Independently score all primary gates using newly executed future commands.
    edited=action==2
    mat[k[edited],:,loc[edited]]*=-1
    same(mat,d['post'])
    commands=execute(obs[:,:,9:],mat)
    same(commands,d['post_future'])
    actual=commands[k,f]*np.where(external&~free&(action==3),-1,1)[:,None]
    passed=(amp[k,f,9:]+actual)**2<=.2*amp[k,f,9:]**2
    same(np.packbits(passed,axis=1),d['transfer'])
    valid=(passed.mean(1)>=.90)&(mat==b).all((1,2))
    keep=((commands==step[:,:,9:]).all(2)|(np.arange(5)==f[:,None])).all(1)
    target=free&(loc==f)
    repair=(target&valid&keep&edited)[i]
    bypass=(target&valid&(action==3))[i+1]
    pair=repair&bypass
    metrics=dict(active_target=target[i].mean(),active_repair=repair.mean(),active_bypass=bypass.mean(),
                 active_paired=pair.mean(),active_W_edit=edited[i+1].mean(),active_Wm_edit=edited[i+3].mean(),
                 active_N_edit=edited[i+4].mean(),active_N_alert=alert[i+4].mean(),
                 active_Im_wait=(action[i+2]==1).mean(),active_Wm_wait=(action[i+3]==1).mean(),
                 active_Im_test=query[i+2].mean(),active_Wm_test=query[i+3].mean())
    gains=[]
    for arm in ['random','swap']:
        other=d[arm+'_plan']
        same(query,other>=0)
        if arm=='swap':
            same(plan,other)
            same(d['swap_answer'][i],d['active_answer'][i+1])
            same(d['swap_answer'][i+1],d['active_answer'][i])
        else:
            same(other[query],d['lottery'][ix[query]])
        available=(other//5==keys[:,0])&(other%5==keys[:,1])&query
        same(available,d[arm+'_free'])
        a2=d[arm+'_action']
        joint=(available&(loc==f)&(a2==2))[i]&(available&(loc==f)&(a2==3))[i+1]
        assert (valid[i+4]).all()
        gains.append(pair.mean()-joint.mean())
        metrics['gain_'+arm]=gains[-1]
    for name,val in metrics.items():
        close(float(row[name]),val)
    ok=(target[i].mean()>=.8 and min(repair.mean(),bypass.mean())>=.75 and
        max(edited[i+z].mean() for z in [1,3,4])<=.05 and
        (action[i+2]==1).mean()>=.85 and query[i+2].mean()<=.15 and
        alert[i+4].mean()<=.15 and min(gains)>=.4)
    assert int(row['pass'])==int(ok)
    return int(ok)

if __name__=='__main__':
    with (ROOT/'results/systems.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(set(r['seed'] for r in rows))==24
    verdict=[verify(r) for r in rows]
    print('24 archives, 6144 matched sets, 30720 episodes verified')
    print('pilot',sum(verdict[:7]),'of 7, main',sum(verdict[7:20]),'of 13, additional',sum(verdict[20:]),'of 4')
