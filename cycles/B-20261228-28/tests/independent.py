"""Matrix, policy and gate audit with no imports from the agent or simulator."""
import csv, io, json, zipfile, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def unpack(path):
    with zipfile.ZipFile(path) as z:
        assert not z.testzip()
        return json.loads(z.read('metadata.json')), {s[:-4]:np.load(io.BytesIO(z.read(s)),allow_pickle=False)
            for s in z.namelist() if s.endswith('.npy')}

def close(x,y,tol=1.e-10):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0)

def same(x,y):
    assert np.array_equal(x,y)

def value(d,stage,x):
    def get(k):
        return d['live_state_'+k][stage]
    return np.tanh(x@get('w')+get('b'))@get('v')+get('a')[0]

def check(row,prefix=''):
    seed=int(row['seed'])
    _,base=unpack(ROOT/f'artifacts/revise_{seed}.zip')
    oldseed=int(row['parent'])-50000
    _,parent=unpack(ROOT.parent/f'B-20261228-27/artifacts/probe_{oldseed}.zip')
    same(base['decoder'],parent['decoder'])
    d=base
    if prefix:
        _,extra=unpack(ROOT/f'artifacts/{prefix}{seed}.zip')
        d={**base,**extra}
    n=len(d['fault'])
    k=np.arange(n)
    f=d['fault']
    c=d['loc']
    eligible=d['plan']>=0
    same(d['loc'],d['candidate'][::5])
    same(d['candidate'][::5],d['candidate'][1::5])
    same(d['history'][::5],d['history'][1::5])
    same(d['offers'][::5],d['offers'][1::5])
    same(d['base'],eligible&(d['plan']//5==d['key'][:,0])&(d['plan']%5==d['key'][:,1]))
    assert n==256 and sorted(d['order'])==[0,1,2,3]
    close(d['profile']@d['profile'].T,np.eye(2))
    close(np.linalg.norm(d['live_state_wave'],axis=-1),1.)
    wave=d['live_state_wave'][-1][d['order']]
    p=np.r_[1.,np.minimum(1,1.15*np.abs(np.einsum('ij,ij->i',wave[1:3],d['profile']))),0.]
    b=d['decoder']
    slot=np.minimum(c,4)
    z=d['probe_amp'][k,slot].astype(float)
    obs=(d['code'].T[slot,None,:]*z[...,None]+d['probe_noise'][k,slot])/100
    original=obs@b
    cmd=np.rint(original[k,:,slot]*25)*4
    same(cmd,d['probe_step'][k,slot])
    before=int(d['change'][0])
    xdiag=np.array([[1.,1.],[-1.,-1.],[1.,-1.],[-1.,1.]])
    test=value(d,-1,xdiag)
    contrast=test[:2].mean()-test[2:].mean()
    close(contrast,float(row['active_contrast']))
    drops=[]
    strict=[]
    joint=[]
    for r in range(4):
        prob=np.stack([d['base']*(r==0),d['base']*p[r]],1)
        pol=d['polarity'][:,None,None]
        off=np.broadcast_to(pol^d['wflip'][:,None,0],(n,2,d['coin'].shape[1]))
        on=pol^d['wflip'][:,None,1]^(d['coin'][:,None,:]>=prob[:,:,None])
        count=np.stack((off.sum(2),on.sum(2)),2)
        same(count,d['active_counts'][r])
        x=count*(2./d['coin'].shape[1])-1
        score=value(d,-1,x)
        # At the pre-change checkpoint the synthesized waveform was different.
        v0=value(d,before,d['before_counts'][r].astype(float)*2./d['coin'].shape[1]-1)
        same(d['before_counts'][r,:,0],count[:,0])
        close(score,d['active_value'][r],1.e-6)
        close(v0,d['before_value'][r],1.e-6)
        drops.append((v0[eligible,0]-score[eligible,0]).mean())
        close(drops[-1],float(row['SABU'[r]+'_drop']),1.e-6)
        method=np.where(eligible,np.c_[np.full(n,.62),score[:,0],score[:,1]-.06].argmax(1),0)
        same(method,d['active_method'][r])
        used=method>0
        actual=prob[k,np.maximum(0,method-1)]
        close(actual,d['active_prob'][r],1.e-6)
        linked=d['path_coin']>=actual[:,None]
        flip=d['probe_draw'][k,slot]==0
        res=[]
        for j in range(2):
            reverse=(c==f)[:,None] & (True if j==0 else linked[:,:5])
            ans=(((z+np.where(reverse,-cmd,cmd))**2>.2*z**2)^flip)&used[:,None]
            same(np.packbits(ans,axis=1)[:,0],d['active_answer'][r,:,j])
            same(d['active_answer'][r,:,j],d['swap_answer'][r,:,1-j])
            def actor(sign):
                h=np.c_[d['x'],2*ans.mean(1)-1,np.full(n,sign)]
                return np.tanh(h@parent['actor_w']+parent['actor_b'])@parent['actor_v']+parent['actor_a'][0]
            a=np.where(used,1+np.c_[np.full(n,.62),actor(-1),actor(1)].argmax(1),(c<5).astype(int))
            same(a,d['active_action'][r,:,j])
            mat=np.tile(b,(n,1,1))
            if j==0:
                mat[k,:,f]*=-1
            q=a==2
            mat[k[q],:,c[q]]*=-1
            same(mat,d['active_post'][r,:,j])
            amp=d['amp'][k,f,9:].astype(float)
            signals=(amp[...,None]*d['code'].T[f,None,:]+d['noise'][k,f,9:])/100
            move=np.rint((signals@mat)[k,:,f]*25)*4
            if j==1:
                move*=np.where((a==3)[:,None]&linked[:,5:],-1,1)
            ok=(move+amp)**2<=.2*amp**2
            same(ok.sum(1),d['active_passed'][r,:,j])
            valid=(mat==b).all((1,2))&(c==f)&(ok.mean(1)>=.90)
            res.append(valid&(a==j+2))
        joint.append(res[0]&res[1]&d['base'])
        strict.append(joint[-1]&(actual>=.95)&((r==0)|(method==2)))
    pair=np.mean(joint[1:3])
    both=np.mean(strict[1:3])
    close(pair,float(row['active_AB_pair']))
    close(both,float(row['active_AB_strict']))
    gains={}
    for arm in ('before','initial','swap'):
        a=d[arm+'_action'][1:3]
        other=(a[:,:,0]==2)&(a[:,:,1]==3)&(c==f)&d['base']&(d[arm+'_passed'][1:3]>=29).all(2)
        gains[arm]=pair-other.mean()
        close(gains[arm],float(row['gain_'+arm]))
    action=d['active_action'][:,:,1]
    gates=[np.mean(drops[1:3])>=.15,abs(drops[0])<=.1,contrast>=.2,min(p[1:3])>=.95,
           both>=.75,(action[1:3]==2).mean()<=.05,strict[0].mean()>=.75,
           (d['active_method'][0]==1).mean()>=.75,(action[3]==1).mean()>=.8,
           (action[3]==2).mean()<=.05,(d['active_normal_action']==2).mean()<=.05,
           gains['before']>=.30,gains['initial']>=.30,gains['swap']>=.40]
    assert int(row['pass'])==int(all(gates))
    return int(all(gates))

def main(prefix=''):
    with (ROOT/f'results/{prefix}systems.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(set(r['seed'] for r in rows))==24
    verdict=[check(r,prefix) for r in rows]
    print(prefix or 'main','24 systems verified, 6144 matched sets')
    print('pilot',sum(verdict[:7]),'of 7, main',sum(verdict[7:20]),'of 13, additional',sum(verdict[20:]),'of 4')
if __name__=='__main__':
    import sys
    main(sys.argv[1] if len(sys.argv)>1 else '')
